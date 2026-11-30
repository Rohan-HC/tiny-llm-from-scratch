"""Render the Phase 4 systems benchmark report."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

DEFAULT_RESULTS = "reports/phase4_results.json"
DEFAULT_OUT = "reports/phase4.md"
DEFAULT_CHART_DIR = "reports"

PRODUCER = "python -m tiny_llm.benchmark"

KV_SPEEDUP_TARGET = 3.0
QUANT_MAX_LOSS_INCREASE = 0.1
QUANT_MEMORY_REDUCTION_TARGET = 2.0
TRITON_MAX_ABS_DIFF_LIMIT = 0.1

CHART_FILES = {
    "kv_cache": "phase4_kv_cache.png",
    "quantization": "phase4_quantization.png",
    "speculative": "phase4_speculative.png",
    "triton": "phase4_triton.png",
    "server": "phase4_server.png",
}


def _load_json(path: str | Path, producer: str) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"missing input file: {path} (generate it with `{producer}`)"
        )
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _fmt_int(value) -> str:
    return f"{int(value):,}"


def _fmt_tps(value) -> str:
    return f"{float(value):,.1f}"


def _fmt_ms(value) -> str:
    return f"{float(value):,.2f}"


def _fmt_mb(value) -> str:
    return f"{float(value):,.3f}"


def _fmt_loss(value) -> str:
    return f"{float(value):.4f}"


def _fmt_signed_loss(value) -> str:
    return f"{float(value):+.4f}"


def _fmt_speedup(value) -> str:
    return f"{float(value):.2f}x"


def _fmt_pct(value) -> str:
    return f"{float(value):.1f}%"


def _fmt_seconds(value) -> str:
    return f"{float(value):,.3f}"


def _fmt_ppl(value) -> str:
    return f"{float(value):,.2f}"


def _fmt_bytes(value) -> str:
    n = int(value)
    if n >= 1024 * 1024:
        return f"{n:,} bytes ({n / (1024 * 1024):.2f} MB)"
    if n >= 1024:
        return f"{n:,} bytes ({n / 1024:.1f} KB)"
    return f"{n:,} bytes"


def _to_pct(value) -> float:
    value = float(value)
    if 0.0 <= value <= 1.0:
        return value * 100.0
    return value


def _safe_ratio(num, den) -> float:
    num = float(num)
    den = float(den)
    return num / den if den > 0 else 0.0


def _path_text(value) -> str:
    return str(value).replace("\\", "/")


def _relative_chart_link(chart_path: Path, out_path: Path) -> str:
    try:
        rel = os.path.relpath(chart_path.resolve(), out_path.parent.resolve())
    except ValueError:
        rel = chart_path.name
    return Path(rel).as_posix()


def _verdict(results: dict) -> str:
    kv = results["kv_cache"]
    quant = results["quantization"]
    spec = results["speculative"]
    triton = results["triton"]
    server = results["server"]

    kv_speedup = float(kv["speedup"])
    regimes = kv.get("regimes") or []
    best_regime = (
        max(regimes, key=lambda row: float(row["speedup"])) if regimes else None
    )
    if kv_speedup >= KV_SPEEDUP_TARGET:
        kv_phrase = f"KV cache {_fmt_speedup(kv_speedup)} — hit the ≥3x target"
    elif best_regime is not None and float(best_regime["speedup"]) >= KV_SPEEDUP_TARGET:
        kv_phrase = (
            f"KV cache {_fmt_speedup(kv_speedup)} — missed the ≥3x target on "
            f"`{_path_text(kv.get('device', 'this device'))}` (host-dispatch-bound), "
            f"but {_fmt_speedup(float(best_regime['speedup']))} in the compute-bound "
            f"regime ({best_regime['name']}) — target met where compute dominates"
        )
    else:
        kv_phrase = f"KV cache {_fmt_speedup(kv_speedup)} — missed the ≥3x target"

    red = quant["memory_reduction_vs_fp32"]
    max_delta = float(quant["max_val_loss_increase"])
    if max_delta < QUANT_MAX_LOSS_INCREASE:
        quant_target = "within the < 0.1 val-loss target"
    else:
        quant_target = "missed the < 0.1 val-loss target"
    quant_phrase = (
        f"quantization {_fmt_speedup(red['int8'])} (int8) / "
        f"{_fmt_speedup(red['int4'])} (int4) memory reduction vs fp32 with max "
        f"val-loss increase {_fmt_loss(max_delta)} — {quant_target}"
    )

    spec_speedup = float(spec["speedup"])
    acc = _to_pct(spec["speculative"]["acceptance_rate"])
    match_word = "outputs match" if spec["outputs_match"] else "outputs do not match"
    if spec_speedup >= 1.0:
        spec_phrase = (
            f"speculative decoding {_fmt_speedup(spec_speedup)} at "
            f"{_fmt_pct(acc)} acceptance ({match_word})"
        )
    else:
        spec_phrase = (
            f"speculative decoding {_fmt_speedup(spec_speedup)} — slower than "
            f"target-only — at {_fmt_pct(acc)} acceptance ({match_word})"
        )

    if triton.get("available"):
        rows = triton.get("results") or []
        if rows:
            largest = max(rows, key=lambda row: int(row["seq_len"]))
            tr_speedup = float(largest["speedup"])
            tr_diff = float(largest["max_abs_diff"])
            diff_note = (
                " — exceeds the 0.1 tolerance"
                if tr_diff > TRITON_MAX_ABS_DIFF_LIMIT
                else ""
            )
            if tr_speedup >= 1.0:
                tr_phrase = (
                    f"Triton kernel {_fmt_speedup(tr_speedup)} at seq len "
                    f"{_fmt_int(largest['seq_len'])} (max abs diff "
                    f"{_fmt_loss(tr_diff)}{diff_note})"
                )
            else:
                tr_phrase = (
                    f"Triton kernel {_fmt_speedup(tr_speedup)} at seq len "
                    f"{_fmt_int(largest['seq_len'])} — slower than PyTorch "
                    f"(max abs diff {_fmt_loss(tr_diff)}{diff_note})"
                )
        elif triton.get("model_forward"):
            mf = triton["model_forward"]
            tr_speedup = float(mf["speedup"])
            tr_diff = float(mf["max_abs_diff"])
            if tr_speedup >= 1.0:
                tr_phrase = (
                    f"Triton model forward {_fmt_speedup(tr_speedup)} (max abs "
                    f"diff {_fmt_loss(tr_diff)})"
                )
            else:
                tr_phrase = (
                    f"Triton model forward {_fmt_speedup(tr_speedup)} — slower "
                    f"than PyTorch (max abs diff {_fmt_loss(tr_diff)})"
                )
        else:
            tr_phrase = "Triton kernel available but no timings were recorded"
    else:
        tr_phrase = (
            f"Triton kernel unavailable on "
            f"`{_path_text(triton.get('device', 'unknown'))}`"
        )

    server_speedup = float(server["throughput_speedup"])
    if server_speedup > 1.0:
        server_phrase = (
            f"continuous batching server {_fmt_speedup(server_speedup)} throughput"
        )
    else:
        server_phrase = (
            f"continuous batching server {_fmt_speedup(server_speedup)} throughput "
            "— no gain over sequential"
        )

    return (
        f"**Verdict:** {kv_phrase}; {quant_phrase}; {spec_phrase}; {tr_phrase}; "
        f"{server_phrase}."
    )


def _kv_section(kv: dict, chart_link: str | None, charts_disabled: bool) -> str:
    uncached = kv["uncached"]
    cached = kv["cached"]
    speedup = float(kv["speedup"])

    method = (
        "**Method.** A per-layer key/value cache stores the projected K and V "
        "tensors for every past position, so each decode step runs cached "
        "attention over the cached positions plus the new token instead of "
        "recomputing the full prefix. Greedy decoding (`temperature=0`) with the "
        "cache was compared token-for-token against uncached generation on the "
        f"same prompts ({_fmt_int(kv['prompt_tokens'])} prompt tokens, "
        f"{_fmt_int(kv['new_tokens'])} new tokens, batch size "
        f"{_fmt_int(kv['batch_size'])})."
    )

    table = "\n".join(
        [
            f"| Tokens/s | {_fmt_tps(uncached['tokens_per_sec'])} | "
            f"{_fmt_tps(cached['tokens_per_sec'])} | {_fmt_speedup(speedup)} |",
            f"| Latency (ms) | {_fmt_ms(uncached['latency_ms'])} | "
            f"{_fmt_ms(cached['latency_ms'])} | {_fmt_speedup(speedup)} |",
            f"| Total (s) | {_fmt_seconds(uncached['total_s'])} | "
            f"{_fmt_seconds(cached['total_s'])} | {_fmt_speedup(speedup)} |",
        ]
    )

    batch_rows = []
    for row in kv.get("batch") or []:
        batch_rows.append(
            f"| {_fmt_int(row['batch_size'])} | {_fmt_tps(row['uncached_tps'])} | "
            f"{_fmt_tps(row['cached_tps'])} | {_fmt_speedup(row['speedup'])} |"
        )
    batch_table = (
        "\n".join(batch_rows)
        if batch_rows
        else "| _(no batch sweep recorded)_ | — | — | — |"
    )

    match_text = "yes" if kv["outputs_match"] else "no"
    notes = (
        f"Outputs match uncached: **{match_text}**. "
        f"Cache memory: {_fmt_bytes(kv['cache_memory_bytes'])}."
    )
    exact = kv.get("exactness") or {}
    if not kv["outputs_match"] and exact.get("fp32_device_match"):
        notes += (
            f" In fp32 the cached and uncached greedy outputs match exactly "
            f"({_fmt_int(exact.get('fp32_device_diff_tokens', 0))} differing "
            f"tokens); the {_fmt_int(exact.get('primary_diff_tokens', 0))} "
            f"differing token(s) in the primary run come from bf16 "
            f"accumulation-order differences between cached and uncached "
            f"attention, not from a cache logic error."
        )

    regime_rows = []
    for row in kv.get("regimes") or []:
        regime_rows.append(
            f"| {row['name']} | `{_path_text(row['device'])}` | "
            f"{_fmt_int(row['prompt_tokens'])} + {_fmt_int(row['new_tokens'])} | "
            f"{_fmt_tps(row['uncached_tps'])} | {_fmt_tps(row['cached_tps'])} | "
            f"{_fmt_speedup(row['speedup'])} | "
            f"{'yes' if row['outputs_match'] else 'no'} |"
        )
    regime_block = ""
    if regime_rows:
        best = max(kv["regimes"], key=lambda row: float(row["speedup"]))
        regime_block = (
            "**Regime sweep.** The cache's FLOP savings only translate into "
            "wall-clock speedup once per-token compute exceeds host dispatch "
            "overhead. On the laptop GPU the tiny model launches nearly the "
            "same number of PyTorch ops per step with or without the cache "
            "(~213 vs ~211), so the primary GPU result is host-dispatch-bound; "
            "on CPU with a larger model and longer context the cache reaches "
            f"{_fmt_speedup(float(best['speedup']))} ({best['name']}).\n\n"
            "| Regime | Device | Prompt + new | Uncached tok/s | Cached tok/s | "
            "Speedup | Outputs match |\n"
            "|---|---|---:|---:|---:|---:|---|\n" + "\n".join(regime_rows)
        )

    if chart_link is not None:
        chart_block = f"![KV cache tokens/s by batch size]({chart_link})"
    elif charts_disabled:
        chart_block = ""
    else:
        chart_block = "_Chart skipped: KV cache chart data unavailable._"

    parts = [
        "## KV cache",
        method,
        "| Metric | Uncached | Cached | Speedup |\n|---|---:|---:|---:|\n"
        + table,
        notes,
        "**Batch sweep.**\n\n"
        "| Batch size | Uncached tok/s | Cached tok/s | Speedup |\n"
        "|---:|---:|---:|---:|\n" + batch_table,
    ]
    if regime_block:
        parts.append(regime_block)
    if chart_block:
        parts.append(chart_block)
    return "\n\n".join(parts)


def _quantization_section(
    quant: dict, chart_link: str | None, charts_disabled: bool
) -> str:
    variants = quant.get("variants") or []
    method = (
        "**Method.** Symmetric weight-only quantization per output channel: each "
        "weight matrix's rows are scaled by their maximum absolute value and "
        "rounded to int8 or packed int4; weights are dequantized on the fly "
        "during the forward pass, so activations and the KV cache stay in full "
        f"precision. Validation loss is measured on "
        f"{_fmt_int(quant['val_tokens'])} tokens "
        f"({_fmt_int(quant['eval_batches'])} batches of "
        f"{_fmt_int(quant['batch_size'])} × {_fmt_int(quant['block_size'])} "
        "tokens)."
    )

    rows = []
    for variant in variants:
        rows.append(
            f"| {variant['name']} | {_fmt_int(variant['bits'])} | "
            f"{_fmt_mb(variant['memory_mb'])} | {_fmt_loss(variant['val_loss'])} | "
            f"{_fmt_signed_loss(variant['delta_val_loss'])} | "
            f"{_fmt_ppl(variant['val_perplexity'])} | "
            f"{_fmt_tps(variant['tokens_per_sec'])} | "
            f"{_fmt_seconds(variant['quantize_s'])} |"
        )
    table = (
        "\n".join(rows)
        if rows
        else "| _(no variants recorded)_ | — | — | — | — | — | — | — |"
    )

    red_fp32 = quant["memory_reduction_vs_fp32"]
    red_bf16 = quant["memory_reduction_vs_bf16"]
    max_delta = float(quant["max_val_loss_increase"])
    target_word = "met" if max_delta < QUANT_MAX_LOSS_INCREASE else "missed"
    summary = (
        f"**Memory reduction vs fp32:** int8 {_fmt_speedup(red_fp32['int8'])}, "
        f"int4 {_fmt_speedup(red_fp32['int4'])}. "
        f"**Memory reduction vs bf16:** int8 {_fmt_speedup(red_bf16['int8'])}, "
        f"int4 {_fmt_speedup(red_bf16['int4'])}. "
        f"**Max val-loss increase:** {_fmt_loss(max_delta)} "
        f"(target < 0.1 — {target_word})."
    )

    if chart_link is not None:
        chart_block = f"![Quantization memory vs validation loss]({chart_link})"
    elif charts_disabled:
        chart_block = ""
    else:
        chart_block = "_Chart skipped: quantization chart data unavailable._"

    parts = [
        "## Quantization",
        method,
        "| Variant | Bits | Memory (MB) | Val loss | Δ val loss | Perplexity | "
        "Tokens/s | Quantize (s) |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|\n" + table,
        summary,
    ]
    if chart_block:
        parts.append(chart_block)
    return "\n\n".join(parts)


def _speculative_section(
    spec: dict, chart_link: str | None, charts_disabled: bool
) -> str:
    target = spec["target_only"]
    sp = spec["speculative"]
    speedup = float(spec["speedup"])

    method = (
        "**Method.** A smaller draft model "
        f"(`{_path_text(spec['draft_checkpoint'])}`, "
        f"{_fmt_int(spec['draft_params'])} params vs target "
        f"{_fmt_int(spec['target_params'])} params) proposes "
        f"{_fmt_int(spec['draft_tokens'])} tokens autoregressively; the target "
        "model verifies all proposals in a single forward pass and accepts the "
        "longest greedy-matching prefix plus one bonus token. Greedy exactness "
        "was verified against target-only cached generation "
        f"({_fmt_int(spec['prompt_tokens'])} prompt tokens, "
        f"{_fmt_int(spec['new_tokens'])} new tokens)."
    )

    table = "\n".join(
        [
            f"| Tokens/s | {_fmt_tps(target['tokens_per_sec'])} | "
            f"{_fmt_tps(sp['tokens_per_sec'])} | {_fmt_speedup(speedup)} |",
            f"| Latency (ms) | {_fmt_ms(target['latency_ms'])} | "
            f"{_fmt_ms(sp['latency_ms'])} | {_fmt_speedup(speedup)} |",
        ]
    )

    acc = _to_pct(sp["acceptance_rate"])
    match_text = "yes" if spec["outputs_match"] else "no"
    stats = "\n".join(
        [
            f"- Acceptance rate: **{_fmt_pct(acc)}** "
            f"({_fmt_int(sp['accepted'])} accepted / "
            f"{_fmt_int(sp['proposed'])} proposed)",
            f"- Rounds: {_fmt_int(sp['rounds'])}; tokens per round: "
            f"{float(sp['tokens_per_round']):.2f}",
            f"- Outputs match target-only: **{match_text}**",
        ]
    )

    if chart_link is not None:
        chart_block = f"![Speculative decoding throughput]({chart_link})"
    elif charts_disabled:
        chart_block = ""
    else:
        chart_block = "_Chart skipped: speculative decoding chart data unavailable._"

    parts = [
        "## Speculative decoding",
        method,
        "| Metric | Target-only | Speculative | Speedup |\n"
        "|---|---:|---:|---:|\n" + table,
        stats,
    ]
    if speedup < 1.0:
        parts.append(
            f"Each round runs {_fmt_int(spec['draft_tokens'])} draft decode "
            "steps plus one target verification pass; on this tiny model both "
            "forwards are dominated by host dispatch overhead, so the draft "
            "work roughly cancels the fewer target passes."
        )
    if chart_block:
        parts.append(chart_block)
    return "\n\n".join(parts)


def _triton_section(
    triton: dict, chart_link: str | None, charts_disabled: bool
) -> str:
    available = bool(triton.get("available"))
    rows = triton.get("results") or []

    method = (
        "**Method.** A fused causal attention forward kernel with tiled online "
        "softmax computes attention in a single Triton kernel launch, compared "
        "against the explicit PyTorch attention baseline (`QKᵀ / √d`, causal "
        "mask, softmax, weighted sum)."
    )

    if not available:
        device = _path_text(triton.get("device", "unknown"))
        body = (
            f"Triton kernel results are unavailable on `{device}` (Triton "
            "requires a CUDA GPU and a working Triton install), so no kernel "
            "timings were recorded."
        )
        return "\n\n".join(
            [
                "## Triton kernel",
                method,
                body,
                "_Chart skipped: Triton kernel results are unavailable._",
            ]
        )

    config_line = (
        f"Benchmark: batch size {_fmt_int(triton['batch_size'])}, "
        f"{_fmt_int(triton['n_head'])} heads, head dim "
        f"{_fmt_int(triton['head_dim'])}, dtype `{triton['dtype']}` on "
        f"`{_path_text(triton['device'])}`."
    )

    table_rows = []
    for row in rows:
        table_rows.append(
            f"| {_fmt_int(row['seq_len'])} | {_fmt_ms(row['pytorch_ms'])} | "
            f"{_fmt_ms(row['triton_ms'])} | {_fmt_speedup(row['speedup'])} | "
            f"{_fmt_loss(row['max_abs_diff'])} |"
        )
    table = (
        "\n".join(table_rows)
        if table_rows
        else "| _(no sequence lengths recorded)_ | — | — | — | — |"
    )

    parts = [
        "## Triton kernel",
        method,
        config_line,
        "| Seq len | PyTorch (ms) | Triton (ms) | Speedup | Max abs diff |\n"
        "|---:|---:|---:|---:|---:|\n" + table,
    ]

    model_forward = triton.get("model_forward")
    if model_forward:
        fp32_diff = model_forward.get("fp32_max_abs_diff")
        if fp32_diff is not None:
            diff_text = (
                f"bf16 logits max abs diff "
                f"{_fmt_loss(model_forward['max_abs_diff'])}, fp32 max abs diff "
                f"{_fmt_loss(fp32_diff)}"
            )
        else:
            diff_text = f"max abs diff {_fmt_loss(model_forward['max_abs_diff'])}"
        parts.append(
            f"**Model forward:** PyTorch "
            f"{_fmt_ms(model_forward['pytorch_ms'])} ms vs Triton "
            f"{_fmt_ms(model_forward['triton_ms'])} ms "
            f"({_fmt_speedup(model_forward['speedup'])}), {diff_text}."
        )

    if chart_link is not None:
        chart_block = (
            f"![Triton attention latency vs sequence length]({chart_link})"
        )
    elif charts_disabled:
        chart_block = ""
    else:
        chart_block = "_Chart skipped: no Triton sequence-length results._"
    if chart_block:
        parts.append(chart_block)
    return "\n\n".join(parts)


def _server_section(
    server: dict, chart_link: str | None, charts_disabled: bool
) -> str:
    seq = server["sequential"]
    cb = server["continuous_batching"]
    speedup = float(server["throughput_speedup"])

    method = (
        "**Method.** An HTTP server accepts generation requests into a queue; a "
        "scheduler admits requests into free slots up to "
        f"`max_batch_size` = {_fmt_int(server['max_batch_size'])}, runs one "
        "batched decode step per iteration for all active slots, and streams "
        "tokens back over SSE. "
        f"{_fmt_int(server['num_requests'])} requests of "
        f"{_fmt_int(server['prompt_tokens'])} prompt tokens and "
        f"{_fmt_int(server['max_new_tokens'])} new tokens each were compared "
        "against running the same requests sequentially."
    )

    total_speedup = _safe_ratio(seq["total_s"], cb["total_s"])
    p50_speedup = _safe_ratio(seq["p50_latency_ms"], cb["p50_latency_ms"])
    p95_speedup = _safe_ratio(seq["p95_latency_ms"], cb["p95_latency_ms"])
    table = "\n".join(
        [
            f"| Total (s) | {_fmt_seconds(seq['total_s'])} | "
            f"{_fmt_seconds(cb['total_s'])} | {_fmt_speedup(total_speedup)} |",
            f"| Tokens/s | {_fmt_tps(seq['tokens_per_sec'])} | "
            f"{_fmt_tps(cb['tokens_per_sec'])} | {_fmt_speedup(speedup)} |",
            f"| p50 latency (ms) | {_fmt_ms(seq['p50_latency_ms'])} | "
            f"{_fmt_ms(cb['p50_latency_ms'])} | {_fmt_speedup(p50_speedup)} |",
            f"| p95 latency (ms) | {_fmt_ms(seq['p95_latency_ms'])} | "
            f"{_fmt_ms(cb['p95_latency_ms'])} | {_fmt_speedup(p95_speedup)} |",
        ]
    )

    match_text = "yes" if server["outputs_match_sequential"] else "no"
    notes = f"Outputs match sequential: **{match_text}**."

    if chart_link is not None:
        chart_block = f"![Server throughput]({chart_link})"
    elif charts_disabled:
        chart_block = ""
    else:
        chart_block = "_Chart skipped: server chart data unavailable._"

    parts = [
        "## Continuous batching server",
        method,
        "| Metric | Sequential | Continuous batching | Speedup |\n"
        "|---|---:|---:|---:|\n" + table,
        notes,
    ]
    if chart_block:
        parts.append(chart_block)
    return "\n\n".join(parts)


def _caveats_section(results: dict) -> str:
    cfg = results["config"]
    kv = results["kv_cache"]
    quant = results["quantization"]
    spec = results["speculative"]
    triton = results["triton"]
    server = results["server"]

    bullets: list[str] = []

    kv_speedup = float(kv["speedup"])
    if kv_speedup < KV_SPEEDUP_TARGET:
        regime_note = ""
        regimes = kv.get("regimes") or []
        if regimes:
            best = max(regimes, key=lambda row: float(row["speedup"]))
            if float(best["speedup"]) >= KV_SPEEDUP_TARGET:
                regime_note = (
                    f" The compute-bound regime ({best['name']}) reached "
                    f"{_fmt_speedup(float(best['speedup']))}, meeting the target "
                    "where per-token compute dominates host dispatch overhead."
                )
        bullets.append(
            f"**KV cache missed the ≥3x target:** cached generation reached "
            f"{_fmt_speedup(kv_speedup)} "
            f"({_fmt_tps(kv['uncached']['tokens_per_sec'])} → "
            f"{_fmt_tps(kv['cached']['tokens_per_sec'])} tok/s), below the 3x "
            f"target.{regime_note}"
        )
    if not kv["outputs_match"]:
        exact = kv.get("exactness") or {}
        detail = ""
        if exact.get("fp32_device_match"):
            detail = (
                f" In fp32 the outputs match exactly "
                f"({_fmt_int(exact.get('fp32_device_diff_tokens', 0))} differing "
                f"tokens); the {_fmt_int(exact.get('primary_diff_tokens', 0))} "
                "differing token(s) in the primary run are bf16 "
                "accumulation-order argmax flips, not a cache logic error."
            )
        bullets.append(
            "**KV cache outputs differ from uncached:** greedy cached and "
            "uncached generations did not match token-for-token." + detail
        )

    max_delta = float(quant["max_val_loss_increase"])
    by_name = {variant["name"]: variant for variant in quant.get("variants") or []}
    if max_delta >= QUANT_MAX_LOSS_INCREASE:
        detail = ""
        if "int8" in by_name and "int4" in by_name:
            detail = (
                f" (int8 Δ {_fmt_signed_loss(by_name['int8']['delta_val_loss'])}, "
                f"int4 Δ {_fmt_signed_loss(by_name['int4']['delta_val_loss'])})"
            )
        bullets.append(
            f"**Quantization missed the < 0.1 val-loss target:** max val-loss "
            f"increase {_fmt_loss(max_delta)}{detail} is at or above 0.1."
        )
    red_fp32 = quant["memory_reduction_vs_fp32"]
    low_mem = [
        f"{name} {_fmt_speedup(red_fp32[name])}"
        for name in ("int8", "int4")
        if name in red_fp32
        and float(red_fp32[name]) < QUANT_MEMORY_REDUCTION_TARGET
    ]
    if low_mem:
        bullets.append(
            "**Quantization memory reduction below 2x:** "
            + ", ".join(low_mem)
            + " vs fp32 — below the ≤2x memory target."
        )

    spec_speedup = float(spec["speedup"])
    if spec_speedup < 1.0:
        bullets.append(
            f"**Speculative decoding slower than target-only:** "
            f"{_fmt_speedup(spec_speedup)} "
            f"({_fmt_tps(spec['target_only']['tokens_per_sec'])} → "
            f"{_fmt_tps(spec['speculative']['tokens_per_sec'])} tok/s) at "
            f"{_fmt_pct(_to_pct(spec['speculative']['acceptance_rate']))} "
            "acceptance — below the 1x break-even."
        )
    if not spec["outputs_match"]:
        bullets.append(
            "**Speculative outputs differ from target-only:** greedy speculative "
            "and target-only generations did not match token-for-token."
        )

    if not triton.get("available"):
        bullets.append(
            "**Triton kernel unavailable:** no Triton timings were recorded on "
            f"`{_path_text(triton.get('device', 'unknown'))}` (CUDA GPU and "
            "Triton install required), so the kernel speedup target was not "
            "measured."
        )
    else:
        rows = triton.get("results") or []
        slower = [row for row in rows if float(row["speedup"]) < 1.0]
        if slower:
            detail = ", ".join(
                f"seq {_fmt_int(row['seq_len'])} ({_fmt_speedup(row['speedup'])})"
                for row in sorted(slower, key=lambda row: int(row["seq_len"]))
            )
            bullets.append(
                "**Triton kernel slower than PyTorch at some sequence lengths:** "
                f"{detail} — the kernel did not beat the baseline everywhere."
            )
        large = [
            row
            for row in rows
            if float(row["max_abs_diff"]) > TRITON_MAX_ABS_DIFF_LIMIT
        ]
        model_forward = triton.get("model_forward")
        if not rows and not model_forward:
            bullets.append(
                "**Triton kernel timings missing:** the benchmark reported "
                "Triton as available but recorded no sequence-length or "
                "model-forward timings."
            )
        if model_forward:
            if float(model_forward["speedup"]) < 1.0:
                bullets.append(
                    f"**Triton model forward slower than PyTorch:** "
                    f"{_fmt_speedup(model_forward['speedup'])} "
                    f"({_fmt_ms(model_forward['pytorch_ms'])} ms → "
                    f"{_fmt_ms(model_forward['triton_ms'])} ms)."
                )
            fp32_diff = model_forward.get("fp32_max_abs_diff")
            bf16_diff = float(model_forward["max_abs_diff"])
            if fp32_diff is not None:
                if float(fp32_diff) > TRITON_MAX_ABS_DIFF_LIMIT:
                    large.append(
                        {
                            "seq_len": "model forward (fp32)",
                            "max_abs_diff": fp32_diff,
                        }
                    )
                elif bf16_diff > TRITON_MAX_ABS_DIFF_LIMIT:
                    bullets.append(
                        f"**Triton model-forward bf16 logits differ by up to "
                        f"{_fmt_loss(bf16_diff)}:** the fused kernel matches "
                        f"PyTorch exactly in fp32 (max abs diff "
                        f"{_fmt_loss(fp32_diff)}); the bf16 difference is "
                        "rounding accumulated through the layers, not a kernel "
                        "bug."
                    )
            elif bf16_diff > TRITON_MAX_ABS_DIFF_LIMIT:
                large.append(
                    {
                        "seq_len": "model forward",
                        "max_abs_diff": model_forward["max_abs_diff"],
                    }
                )
        if large:
            worst = max(large, key=lambda row: float(row["max_abs_diff"]))
            if isinstance(worst["seq_len"], str):
                where = worst["seq_len"]
            else:
                where = f"seq len {_fmt_int(worst['seq_len'])}"
            bullets.append(
                f"**Triton kernel numerical difference is large:** max abs diff "
                f"{_fmt_loss(worst['max_abs_diff'])} at {where} exceeds the "
                f"{TRITON_MAX_ABS_DIFF_LIMIT:g} tolerance."
            )

    server_speedup = float(server["throughput_speedup"])
    if server_speedup <= 1.0:
        bullets.append(
            f"**Continuous batching server gave no throughput gain:** "
            f"{_fmt_speedup(server_speedup)} "
            f"({_fmt_tps(server['sequential']['tokens_per_sec'])} → "
            f"{_fmt_tps(server['continuous_batching']['tokens_per_sec'])} tok/s) "
            "— at or below the 1x break-even."
        )
    if not server["outputs_match_sequential"]:
        bullets.append(
            "**Server outputs differ from sequential:** continuous batching did "
            "not reproduce the sequential outputs token-for-token."
        )

    params = int(cfg.get("params", 0))
    device = _path_text(cfg.get("device", "unknown"))
    quant_speed = ""
    if "fp32" in by_name and "int8" in by_name and "int4" in by_name:
        quant_speed = (
            f" (fp32 {_fmt_tps(by_name['fp32']['tokens_per_sec'])} tok/s, "
            f"int8 {_fmt_tps(by_name['int8']['tokens_per_sec'])} tok/s, "
            f"int4 {_fmt_tps(by_name['int4']['tokens_per_sec'])} tok/s)"
        )
    bullets.extend(
        [
            (
                "**Single run:** each benchmark is a single timing run (with "
                "warmup) on one seed; there are no repeated trials or confidence "
                "intervals, so small differences may be noise."
            ),
            (
                f"**Tiny model:** the benchmarked model is tiny "
                f"({_fmt_int(params)} parameters, ~940k), so fixed Python and "
                "kernel-launch overheads dominate and speedups may not transfer "
                "to larger models."
            ),
            (
                f"**Laptop GPU:** timings were measured on `{device}` "
                "(laptop-class hardware, not a datacenter GPU), so absolute "
                "numbers and speedups will differ on other hardware."
            ),
            (
                "**Timings include Python and launch overhead:** wall-clock "
                "timings wrap Python generation loops and kernel launches, so "
                "short generations and small kernels are dominated by host "
                "overhead."
            ),
            (
                "**Weight-only quantization:** int8 and int4 quantize weights "
                "only and dequantize on the fly, so tokens/s may drop relative "
                f"to fp32/bf16 even as memory shrinks{quant_speed}; activations "
                "and the KV cache remain full precision."
            ),
        ]
    )
    return "## What failed / caveats\n\n" + "\n".join(f"- {b}" for b in bullets)


def _next_steps_section(results: dict) -> str:
    bullets = [
        (
            "**Fuse dequantization into kernels:** write int8/int4 matmul "
            "kernels (Triton or CUDA) that consume packed weights directly "
            "instead of dequantizing on the fly, recovering tokens/s while "
            "keeping the memory win."
        ),
        (
            "**Paged KV cache:** allocate the KV cache in fixed-size blocks with "
            "a block table so variable-length requests do not reserve `max_len` "
            "per slot, cutting cache memory and enabling prefix sharing."
        ),
        (
            "**Batched speculative decoding:** run the draft model across the "
            "batch and verify multiple requests per target forward pass so "
            "speculation still helps at batch sizes above 1."
        ),
        (
            "**CUDA graphs:** capture the decode step and the Triton attention "
            "kernel in a CUDA graph to remove the Python and launch overhead "
            "that dominates this tiny model."
        ),
        (
            "**Larger models and HTTP load testing:** repeat the benchmarks on a "
            "larger checkpoint (e.g. s3/s4) and drive the server with a real "
            "HTTP load generator (concurrent clients, streaming) to measure "
            "throughput and tail latency under realistic traffic."
        ),
    ]
    return "## Next steps\n\n" + "\n".join(f"- {b}" for b in bullets)


def _render_kv_cache_chart(kv: dict, chart_path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    batch = kv.get("batch") or []
    if batch:
        labels = [f"batch {int(row['batch_size'])}" for row in batch]
        uncached = [float(row["uncached_tps"]) for row in batch]
        cached = [float(row["cached_tps"]) for row in batch]
    else:
        labels = [f"batch {int(kv['batch_size'])}"]
        uncached = [float(kv["uncached"]["tokens_per_sec"])]
        cached = [float(kv["cached"]["tokens_per_sec"])]

    x = list(range(len(labels)))
    width = 0.36
    regimes = kv.get("regimes") or []
    if regimes:
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    else:
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        ax2 = None
    bars_uncached = ax.bar(
        [i - width / 2 for i in x],
        uncached,
        width=width,
        color="tab:gray",
        label="uncached",
    )
    bars_cached = ax.bar(
        [i + width / 2 for i in x],
        cached,
        width=width,
        color="tab:blue",
        label="cached",
    )
    for bars in (bars_uncached, bars_cached):
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height,
                f"{height:,.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    top = max(uncached + cached) if uncached or cached else 0.0
    ax.set_ylim(0, top * 1.15 if top > 0 else 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Batch size")
    ax.set_ylabel("Tokens/s")
    ax.set_title("KV cache: generation throughput by batch size")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    if ax2 is not None:
        names = [str(row["name"]) for row in regimes]
        speedups = [float(row["speedup"]) for row in regimes]
        y = list(range(len(names)))
        colors = ["tab:green" if s >= 3.0 else "tab:orange" for s in speedups]
        bars = ax2.barh(y, speedups, color=colors)
        ax2.axvline(
            3.0, color="tab:red", linestyle="--", linewidth=1, label="3x target"
        )
        for bar, value in zip(bars, speedups):
            ax2.text(
                value,
                bar.get_y() + bar.get_height() / 2,
                f" {value:.2f}x",
                va="center",
                fontsize=8,
            )
        ax2.set_yticks(y)
        ax2.set_yticklabels(names, fontsize=8)
        ax2.invert_yaxis()
        ax2.set_xlabel("Speedup (uncached / cached)")
        ax2.set_title("KV cache speedup by regime")
        ax2.grid(True, axis="x", alpha=0.3)
        ax2.legend(fontsize=8)
    fig.tight_layout()
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    return True


def _render_quantization_chart(quant: dict, chart_path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    variants = quant.get("variants") or []
    if not variants:
        return False

    colors = {
        "fp32": "tab:blue",
        "bf16": "tab:orange",
        "int8": "tab:green",
        "int4": "tab:red",
    }
    markers = {"fp32": "o", "bf16": "s", "int8": "^", "int4": "D"}
    max_mem = max(float(variant["memory_mb"]) for variant in variants)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for idx, variant in enumerate(variants):
        name = str(variant["name"])
        x = float(variant["memory_mb"])
        y = float(variant["val_loss"])
        ax.scatter(
            [x],
            [y],
            s=90,
            color=colors.get(name, "tab:gray"),
            marker=markers.get(name, "o"),
            edgecolor="white",
            zorder=4,
            label=name,
        )
        on_right = x >= max_mem
        if on_right:
            offset = (-8, 8)
            ha = "right"
            va = "bottom"
        elif idx % 2 == 0:
            offset = (8, 8)
            ha = "left"
            va = "bottom"
        else:
            offset = (8, -8)
            ha = "left"
            va = "top"
        ax.annotate(
            f"{name}\n{y:.4f} loss",
            xy=(x, y),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=8,
        )
    ax.set_xlabel("Model memory (MB)")
    ax.set_ylabel("Validation loss (nats/token)")
    ax.set_title("Quantization: memory vs validation loss")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    ax.margins(0.18)
    fig.tight_layout()
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    return True


def _render_speculative_chart(spec: dict, chart_path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    labels = ["Target-only", "Speculative"]
    values = [
        float(spec["target_only"]["tokens_per_sec"]),
        float(spec["speculative"]["tokens_per_sec"]),
    ]
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    bars = ax.bar(labels, values, color=["tab:blue", "tab:green"], width=0.55)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:,.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    top = max(values) if values else 0.0
    ax.set_ylim(0, top * 1.4 if top > 0 else 1.0)
    acc = _to_pct(spec["speculative"]["acceptance_rate"])
    ax.text(
        0.03,
        0.97,
        f"acceptance {_fmt_pct(acc)}\nspeedup {_fmt_speedup(spec['speedup'])}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox=dict(
            boxstyle="round,pad=0.3",
            facecolor="white",
            edgecolor="gray",
            alpha=0.85,
        ),
    )
    ax.set_ylabel("Tokens/s")
    ax.set_title("Speculative decoding throughput")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    return True


def _render_triton_chart(triton: dict, chart_path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import NullFormatter
    except ImportError:
        return False

    rows = sorted(
        triton.get("results") or [], key=lambda row: int(row["seq_len"])
    )
    if not rows:
        return False

    seq_lens = [int(row["seq_len"]) for row in rows]
    pytorch_ms = [float(row["pytorch_ms"]) for row in rows]
    triton_ms = [float(row["triton_ms"]) for row in rows]

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(
        seq_lens,
        pytorch_ms,
        marker="o",
        linewidth=2,
        color="tab:blue",
        label="PyTorch attention",
    )
    ax.plot(
        seq_lens,
        triton_ms,
        marker="s",
        linewidth=2,
        color="tab:green",
        label="Triton fused attention",
    )
    if min(seq_lens) > 0:
        ax.set_xscale("log")
        ax.set_xticks(seq_lens)
        ax.set_xticklabels([str(seq_len) for seq_len in seq_lens])
        ax.xaxis.set_minor_formatter(NullFormatter())
    if min(pytorch_ms + triton_ms) > 0:
        ax.set_yscale("log")
    ax.set_xlabel("Sequence length (log scale)")
    ax.set_ylabel("Latency (ms, log scale)")
    ax.set_title("Attention latency vs sequence length")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    return True


def _render_server_chart(server: dict, chart_path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    labels = ["Sequential", "Continuous batching"]
    values = [
        float(server["sequential"]["tokens_per_sec"]),
        float(server["continuous_batching"]["tokens_per_sec"]),
    ]
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    bars = ax.bar(labels, values, color=["tab:gray", "tab:green"], width=0.55)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:,.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    top = max(values) if values else 0.0
    ax.set_ylim(0, top * 1.18 if top > 0 else 1.0)
    ax.set_ylabel("Tokens/s")
    ax.set_title("Continuous batching server throughput")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    return True


def _build_report(
    results_path: str | Path = DEFAULT_RESULTS,
    out_path: str | Path = DEFAULT_OUT,
    chart_dir: str | Path = DEFAULT_CHART_DIR,
) -> tuple[str, dict[str, bool]]:
    results = _load_json(results_path, PRODUCER)

    out_path = Path(out_path)
    chart_dir = Path(chart_dir)

    kv = results["kv_cache"]
    quant = results["quantization"]
    spec = results["speculative"]
    triton = results["triton"]
    server = results["server"]

    chart_paths = {
        key: chart_dir / filename for key, filename in CHART_FILES.items()
    }
    written = {
        "kv_cache": _render_kv_cache_chart(kv, chart_paths["kv_cache"]),
        "quantization": _render_quantization_chart(
            quant, chart_paths["quantization"]
        ),
        "speculative": _render_speculative_chart(
            spec, chart_paths["speculative"]
        ),
        "triton": _render_triton_chart(triton, chart_paths["triton"]),
        "server": _render_server_chart(server, chart_paths["server"]),
    }
    charts_disabled = not any(written.values())
    links = {
        key: (
            _relative_chart_link(chart_paths[key], out_path)
            if written[key]
            else None
        )
        for key in chart_paths
    }

    sections = [
        "# Phase 4 — Systems: making inference fast and small",
        _verdict(results),
    ]
    if charts_disabled:
        sections.append(
            "_Charts skipped: matplotlib is unavailable, so the five Phase 4 "
            "charts were not rendered._"
        )
    sections.extend(
        [
            _kv_section(kv, links["kv_cache"], charts_disabled),
            _quantization_section(
                quant, links["quantization"], charts_disabled
            ),
            _speculative_section(spec, links["speculative"], charts_disabled),
            _triton_section(triton, links["triton"], charts_disabled),
            _server_section(server, links["server"], charts_disabled),
            _caveats_section(results),
            _next_steps_section(results),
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
    results_path: str | Path = DEFAULT_RESULTS,
    out_path: str | Path = DEFAULT_OUT,
    chart_dir: str | Path = DEFAULT_CHART_DIR,
) -> str:
    """Render the Phase 4 report, write it to ``out_path``, and return the markdown."""
    markdown, _ = _build_report(
        results_path=results_path,
        out_path=out_path,
        chart_dir=chart_dir,
    )
    return markdown


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render the Phase 4 systems benchmark report."
    )
    parser.add_argument(
        "--results",
        default=DEFAULT_RESULTS,
        help=f"phase 4 results JSON (default: {DEFAULT_RESULTS})",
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
    try:
        _, written = _build_report(
            results_path=args.results,
            out_path=args.out,
            chart_dir=args.chart_dir,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    print(f"Wrote report: {args.out}")
    chart_dir = Path(args.chart_dir)
    for key, filename in CHART_FILES.items():
        path = chart_dir / filename
        if written[key]:
            print(f"Wrote chart: {path}")
        elif key == "triton":
            print(f"Skipped Triton chart (results unavailable): {path}")
        else:
            print(f"Skipped chart (matplotlib unavailable): {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
