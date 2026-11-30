from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

_MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "src" / "tiny_llm" / "phase4_report.py"
)
_spec = importlib.util.spec_from_file_location("phase4_report", _MODULE_PATH)
phase4_report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(phase4_report)
build_report = phase4_report.build_report
main = phase4_report.main

REQUIRED_HEADINGS = [
    "# Phase 4 — Systems: making inference fast and small",
    "## KV cache",
    "## Quantization",
    "## Speculative decoding",
    "## Triton kernel",
    "## Continuous batching server",
    "## What failed / caveats",
    "## Next steps",
]

CHART_NAMES = [
    "phase4_kv_cache.png",
    "phase4_quantization.png",
    "phase4_speculative.png",
    "phase4_triton.png",
    "phase4_server.png",
]


def _variant(name, bits, memory_bytes, val_loss, delta, tps, quantize_s):
    return {
        "name": name,
        "bits": bits,
        "memory_bytes": memory_bytes,
        "memory_mb": memory_bytes / 1e6,
        "val_loss": val_loss,
        "val_perplexity": round(math.exp(val_loss), 2),
        "delta_val_loss": delta,
        "tokens_per_sec": tps,
        "quantize_s": quantize_s,
    }


def _results(hit: bool = True) -> dict:
    if hit:
        kv_cached_tps = 1896.6
        kv_speedup = 4.60
        kv_cached_total = 0.0337
        kv_cached_latency = 0.53
        batch = [
            {
                "batch_size": 1,
                "uncached_tps": 412.3,
                "cached_tps": 1896.6,
                "speedup": 4.60,
            },
            {
                "batch_size": 8,
                "uncached_tps": 1234.5,
                "cached_tps": 5432.1,
                "speedup": 4.40,
            },
        ]
        int8_delta = 0.0124
        int4_delta = 0.0233
        spec_tps = 612.5
        spec_speedup = 1.49
        spec_latency = 1.63
        spec_accepted = 235
        spec_rounds = 14
        spec_tpr = 4.57
        triton_results = [
            {
                "seq_len": 128,
                "pytorch_ms": 0.42,
                "triton_ms": 0.31,
                "speedup": 1.35,
                "max_abs_diff": 0.0078,
            },
            {
                "seq_len": 256,
                "pytorch_ms": 1.25,
                "triton_ms": 0.82,
                "speedup": 1.52,
                "max_abs_diff": 0.0117,
            },
            {
                "seq_len": 512,
                "pytorch_ms": 4.10,
                "triton_ms": 2.35,
                "speedup": 1.74,
                "max_abs_diff": 0.0156,
            },
            {
                "seq_len": 1024,
                "pytorch_ms": 14.80,
                "triton_ms": 7.90,
                "speedup": 1.87,
                "max_abs_diff": 0.0234,
            },
        ]
        server_cb_total = 4.567
        server_cb_tps = 168.2
        server_cb_p50 = 234.56
        server_cb_p95 = 345.67
        server_speedup = 2.70
    else:
        kv_cached_tps = 987.6
        kv_speedup = 2.40
        kv_cached_total = 0.0648
        kv_cached_latency = 1.01
        batch = [
            {
                "batch_size": 1,
                "uncached_tps": 412.3,
                "cached_tps": 987.6,
                "speedup": 2.40,
            },
            {
                "batch_size": 8,
                "uncached_tps": 1234.5,
                "cached_tps": 2962.8,
                "speedup": 2.40,
            },
        ]
        int8_delta = 0.0456
        int4_delta = 0.1234
        spec_tps = 356.8
        spec_speedup = 0.87
        spec_latency = 2.80
        spec_accepted = 126
        spec_rounds = 22
        spec_tpr = 2.91
        triton_results = [
            {
                "seq_len": 128,
                "pytorch_ms": 0.42,
                "triton_ms": 0.31,
                "speedup": 1.35,
                "max_abs_diff": 0.0078,
            },
            {
                "seq_len": 256,
                "pytorch_ms": 1.25,
                "triton_ms": 0.82,
                "speedup": 1.52,
                "max_abs_diff": 0.0117,
            },
            {
                "seq_len": 512,
                "pytorch_ms": 4.10,
                "triton_ms": 4.46,
                "speedup": 0.92,
                "max_abs_diff": 0.1562,
            },
            {
                "seq_len": 1024,
                "pytorch_ms": 14.80,
                "triton_ms": 17.01,
                "speedup": 0.87,
                "max_abs_diff": 0.0234,
            },
        ]
        server_cb_total = 13.456
        server_cb_tps = 57.1
        server_cb_p50 = 534.56
        server_cb_p95 = 612.34
        server_speedup = 0.92

    fp32_loss = 2.0688
    variants = [
        _variant("fp32", 32, 3_760_128, fp32_loss, 0.0, 412.3, 0.0),
        _variant("bf16", 16, 1_880_064, 2.0691, 0.0003, 398.7, 0.0),
        _variant(
            "int8",
            8,
            1_020_000,
            round(fp32_loss + int8_delta, 4),
            int8_delta,
            245.6,
            0.042,
        ),
        _variant(
            "int4",
            4,
            560_000,
            round(fp32_loss + int4_delta, 4),
            int4_delta,
            178.9,
            0.051,
        ),
    ]
    by_name = {variant["name"]: variant for variant in variants}

    return {
        "config": {
            "checkpoint": "checkpoints/phase2/clean/best.pt",
            "tokenizer": "data/phase2/tokenizer.json",
            "data_dir": "data/phase2/clean",
            "draft_checkpoint": "checkpoints/phase3/scaling/s1/best.pt",
            "device": "cuda",
            "dtype": "bfloat16",
            "block_size": 128,
            "params": 940_032,
            "seed": 1337,
        },
        "kv_cache": {
            "prompt_tokens": 16,
            "new_tokens": 64,
            "batch_size": 1,
            "uncached": {
                "tokens_per_sec": 412.3,
                "latency_ms": 2.43,
                "total_s": 0.1552,
            },
            "cached": {
                "tokens_per_sec": kv_cached_tps,
                "latency_ms": kv_cached_latency,
                "total_s": kv_cached_total,
            },
            "speedup": kv_speedup,
            "outputs_match": True,
            "cache_memory_bytes": 1_048_576,
            "batch": batch,
        },
        "quantization": {
            "val_tokens": 204_800,
            "eval_batches": 50,
            "batch_size": 32,
            "block_size": 128,
            "variants": variants,
            "memory_reduction_vs_fp32": {
                "int8": by_name["fp32"]["memory_bytes"]
                / by_name["int8"]["memory_bytes"],
                "int4": by_name["fp32"]["memory_bytes"]
                / by_name["int4"]["memory_bytes"],
            },
            "memory_reduction_vs_bf16": {
                "int8": by_name["bf16"]["memory_bytes"]
                / by_name["int8"]["memory_bytes"],
                "int4": by_name["bf16"]["memory_bytes"]
                / by_name["int4"]["memory_bytes"],
            },
            "max_val_loss_increase": max(int8_delta, int4_delta),
        },
        "speculative": {
            "draft_checkpoint": "checkpoints/phase3/scaling/s1/best.pt",
            "draft_params": 173_824,
            "target_params": 940_032,
            "draft_tokens": 5,
            "prompt_tokens": 16,
            "new_tokens": 64,
            "target_only": {
                "tokens_per_sec": 412.3,
                "latency_ms": 2.43,
            },
            "speculative": {
                "tokens_per_sec": spec_tps,
                "latency_ms": spec_latency,
                "proposed": 300,
                "accepted": spec_accepted,
                "acceptance_rate": spec_accepted / 300,
                "rounds": spec_rounds,
                "tokens_per_round": spec_tpr,
            },
            "speedup": spec_speedup,
            "outputs_match": True,
        },
        "triton": {
            "available": True,
            "device": "cuda",
            "dtype": "bfloat16",
            "batch_size": 8,
            "n_head": 4,
            "head_dim": 32,
            "results": triton_results,
            "model_forward": {
                "pytorch_ms": 12.34,
                "triton_ms": 10.12,
                "speedup": 1.22,
                "max_abs_diff": 0.0156,
            },
        },
        "server": {
            "max_batch_size": 8,
            "num_requests": 24,
            "max_new_tokens": 32,
            "prompt_tokens": 16,
            "sequential": {
                "total_s": 12.345,
                "tokens_per_sec": 62.2,
                "p50_latency_ms": 512.34,
                "p95_latency_ms": 567.89,
            },
            "continuous_batching": {
                "total_s": server_cb_total,
                "tokens_per_sec": server_cb_tps,
                "p50_latency_ms": server_cb_p50,
                "p95_latency_ms": server_cb_p95,
            },
            "throughput_speedup": server_speedup,
            "outputs_match_sequential": True,
        },
    }


def _write_fixture(tmp_path: Path, results: dict) -> Path:
    results_path = tmp_path / "phase4_results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results_path


def _assert_png(path: Path) -> None:
    assert path.is_file()
    assert path.stat().st_size > 0
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def _stub_charts(monkeypatch, *, triton: bool = True) -> None:
    for name in [
        "_render_kv_cache_chart",
        "_render_quantization_chart",
        "_render_speculative_chart",
        "_render_server_chart",
    ]:
        monkeypatch.setattr(phase4_report, name, lambda *args, **kwargs: True)
    monkeypatch.setattr(
        phase4_report, "_render_triton_chart", lambda *args, **kwargs: triton
    )


def _verdict_line(markdown: str) -> str:
    return next(
        line for line in markdown.splitlines() if line.startswith("**Verdict:**")
    )


def test_build_report_all_targets_hit(tmp_path):
    results = _results(hit=True)
    results_path = _write_fixture(tmp_path, results)
    out_path = tmp_path / "reports" / "phase4.md"
    chart_dir = tmp_path / "reports"

    markdown = build_report(
        results_path, out_path=out_path, chart_dir=chart_dir
    )

    assert out_path.is_file()
    assert out_path.read_text(encoding="utf-8") == markdown
    for heading in REQUIRED_HEADINGS:
        assert heading in markdown

    verdict = _verdict_line(markdown)
    assert "KV cache 4.60x — hit the ≥3x target" in verdict
    assert (
        "quantization 3.69x (int8) / 6.71x (int4) memory reduction vs fp32"
        in verdict
    )
    assert "max val-loss increase 0.0233 — within the < 0.1 val-loss target" in verdict
    assert "speculative decoding 1.49x at 78.3% acceptance (outputs match)" in verdict
    assert "Triton kernel 1.87x at seq len 1,024 (max abs diff 0.0234)" in verdict
    assert "continuous batching server 2.70x throughput" in verdict
    assert "missed" not in verdict
    assert "slower" not in verdict
    assert "no gain" not in verdict

    assert "| Tokens/s | 412.3 | 1,896.6 | 4.60x |" in markdown
    assert "| Latency (ms) | 2.43 | 0.53 | 4.60x |" in markdown
    assert "| Total (s) | 0.155 | 0.034 | 4.60x |" in markdown
    assert "Outputs match uncached: **yes**." in markdown
    assert "Cache memory: 1,048,576 bytes (1.00 MB)." in markdown
    assert "| 8 | 1,234.5 | 5,432.1 | 4.40x |" in markdown
    assert "![KV cache tokens/s by batch size](phase4_kv_cache.png)" in markdown

    assert "| fp32 | 32 | 3.760 | 2.0688 | +0.0000 | 7.92 | 412.3 | 0.000 |" in markdown
    assert "| bf16 | 16 | 1.880 | 2.0691 | +0.0003 | 7.92 | 398.7 | 0.000 |" in markdown
    assert "| int8 | 8 | 1.020 | 2.0812 | +0.0124 | 8.01 | 245.6 | 0.042 |" in markdown
    assert "| int4 | 4 | 0.560 | 2.0921 | +0.0233 | 8.10 | 178.9 | 0.051 |" in markdown
    assert "**Memory reduction vs fp32:** int8 3.69x, int4 6.71x." in markdown
    assert "**Memory reduction vs bf16:** int8 1.84x, int4 3.36x." in markdown
    assert "**Max val-loss increase:** 0.0233 (target < 0.1 — met)." in markdown
    assert (
        "![Quantization memory vs validation loss](phase4_quantization.png)"
        in markdown
    )

    assert "| Tokens/s | 412.3 | 612.5 | 1.49x |" in markdown
    assert "| Latency (ms) | 2.43 | 1.63 | 1.49x |" in markdown
    assert "Acceptance rate: **78.3%** (235 accepted / 300 proposed)" in markdown
    assert "Rounds: 14; tokens per round: 4.57" in markdown
    assert "Outputs match target-only: **yes**" in markdown
    assert "![Speculative decoding throughput](phase4_speculative.png)" in markdown

    assert "| 128 | 0.42 | 0.31 | 1.35x | 0.0078 |" in markdown
    assert "| 256 | 1.25 | 0.82 | 1.52x | 0.0117 |" in markdown
    assert "| 512 | 4.10 | 2.35 | 1.74x | 0.0156 |" in markdown
    assert "| 1,024 | 14.80 | 7.90 | 1.87x | 0.0234 |" in markdown
    assert (
        "**Model forward:** PyTorch 12.34 ms vs Triton 10.12 ms (1.22x), "
        "max abs diff 0.0156." in markdown
    )
    assert (
        "![Triton attention latency vs sequence length](phase4_triton.png)"
        in markdown
    )

    assert "| Total (s) | 12.345 | 4.567 | 2.70x |" in markdown
    assert "| Tokens/s | 62.2 | 168.2 | 2.70x |" in markdown
    assert "| p50 latency (ms) | 512.34 | 234.56 | 2.18x |" in markdown
    assert "| p95 latency (ms) | 567.89 | 345.67 | 1.64x |" in markdown
    assert "Outputs match sequential: **yes**." in markdown
    assert "![Server throughput](phase4_server.png)" in markdown

    assert "**Single run:**" in markdown
    assert "**Tiny model:**" in markdown
    assert "940,032 parameters" in markdown
    assert "**Laptop GPU:**" in markdown
    assert "**Timings include Python and launch overhead:**" in markdown
    assert "**Weight-only quantization:**" in markdown
    assert "dequantize on the fly" in markdown
    assert "KV cache missed the ≥3x target" not in markdown
    assert "Quantization missed the < 0.1 val-loss target" not in markdown
    assert "Speculative decoding slower than target-only" not in markdown
    assert "Triton kernel slower than PyTorch" not in markdown
    assert "Triton kernel numerical difference is large" not in markdown
    assert "Continuous batching server gave no throughput gain" not in markdown

    for needle in [
        "Fuse dequantization into kernels",
        "Paged KV cache",
        "Batched speculative decoding",
        "CUDA graphs",
        "Larger models and HTTP load testing",
    ]:
        assert needle in markdown
    next_steps = markdown.split("## Next steps", 1)[1]
    bullets = [line for line in next_steps.splitlines() if line.startswith("- ")]
    assert 3 <= len(bullets) <= 5

    for name in CHART_NAMES:
        _assert_png(chart_dir / name)
    assert "TBD" not in markdown


def test_build_report_missed_targets_are_called_out(tmp_path, monkeypatch):
    _stub_charts(monkeypatch)
    results = _results(hit=False)
    results_path = _write_fixture(tmp_path, results)
    out_path = tmp_path / "reports" / "phase4.md"
    chart_dir = tmp_path / "reports"

    markdown = build_report(
        results_path, out_path=out_path, chart_dir=chart_dir
    )

    verdict = _verdict_line(markdown)
    assert "KV cache 2.40x — missed the ≥3x target" in verdict
    assert "max val-loss increase 0.1234 — missed the < 0.1 val-loss target" in verdict
    assert (
        "speculative decoding 0.87x — slower than target-only — at 42.0% "
        "acceptance (outputs match)" in verdict
    )
    assert (
        "Triton kernel 0.87x at seq len 1,024 — slower than PyTorch "
        "(max abs diff 0.0234)" in verdict
    )
    assert (
        "continuous batching server 0.92x throughput — no gain over sequential"
        in verdict
    )
    assert "hit the ≥3x target" not in verdict
    assert "within the < 0.1 val-loss target" not in verdict

    assert "**KV cache missed the ≥3x target:**" in markdown
    assert "2.40x (412.3 → 987.6 tok/s), below the 3x target." in markdown
    assert "**Quantization missed the < 0.1 val-loss target:**" in markdown
    assert "max val-loss increase 0.1234" in markdown
    assert "(int8 Δ +0.0456, int4 Δ +0.1234) is at or above 0.1." in markdown
    assert "**Speculative decoding slower than target-only:**" in markdown
    assert "0.87x (412.3 → 356.8 tok/s) at 42.0% acceptance" in markdown
    assert "below the 1x break-even." in markdown
    assert "**Triton kernel slower than PyTorch at some sequence lengths:**" in markdown
    assert "seq 512 (0.92x), seq 1,024 (0.87x)" in markdown
    assert "**Triton kernel numerical difference is large:**" in markdown
    assert "max abs diff 0.1562 at seq len 512 exceeds the 0.1 tolerance." in markdown
    assert "**Continuous batching server gave no throughput gain:**" in markdown
    assert "0.92x (62.2 → 57.1 tok/s) — at or below the 1x break-even." in markdown

    assert "| int4 | 4 | 0.560 | 2.1922 | +0.1234 | 8.95 | 178.9 | 0.051 |" in markdown
    assert "| 512 | 4.10 | 4.46 | 0.92x | 0.1562 |" in markdown
    assert "| 1,024 | 14.80 | 17.01 | 0.87x | 0.0234 |" in markdown
    assert "| Total (s) | 12.345 | 13.456 | 0.92x |" in markdown
    assert "| Tokens/s | 62.2 | 57.1 | 0.92x |" in markdown
    assert "| p50 latency (ms) | 512.34 | 534.56 | 0.96x |" in markdown
    assert "| p95 latency (ms) | 567.89 | 612.34 | 0.93x |" in markdown

    assert "TBD" not in markdown


def test_mismatches_and_unavailable_triton_caveats(tmp_path, monkeypatch):
    _stub_charts(monkeypatch, triton=False)
    results = _results(hit=True)
    results["kv_cache"]["outputs_match"] = False
    results["speculative"]["outputs_match"] = False
    results["server"]["outputs_match_sequential"] = False
    results["triton"] = {
        "available": False,
        "device": "cpu",
        "dtype": "bfloat16",
        "batch_size": 8,
        "n_head": 4,
        "head_dim": 32,
        "results": [],
        "model_forward": None,
    }
    results_path = _write_fixture(tmp_path, results)
    out_path = tmp_path / "reports" / "phase4.md"
    chart_dir = tmp_path / "reports"

    markdown = build_report(
        results_path, out_path=out_path, chart_dir=chart_dir
    )

    verdict = _verdict_line(markdown)
    assert "Triton kernel unavailable on `cpu`" in verdict
    assert "outputs do not match" in verdict

    assert "**KV cache outputs differ from uncached:**" in markdown
    assert "**Speculative outputs differ from target-only:**" in markdown
    assert "**Server outputs differ from sequential:**" in markdown
    assert "**Triton kernel unavailable:**" in markdown
    assert "Triton kernel results are unavailable on `cpu`" in markdown
    assert "_Chart skipped: Triton kernel results are unavailable._" in markdown
    assert "![Triton attention latency vs sequence length]" not in markdown

    assert "![Triton attention latency vs sequence length]" not in markdown


def test_chart_links_relative_when_chart_dir_differs(tmp_path, monkeypatch):
    _stub_charts(monkeypatch)
    results_path = _write_fixture(tmp_path, _results(hit=True))
    out_path = tmp_path / "docs" / "phase4.md"
    chart_dir = tmp_path / "charts"

    markdown = build_report(
        results_path, out_path=out_path, chart_dir=chart_dir
    )

    assert out_path.is_file()
    assert (
        "![KV cache tokens/s by batch size](../charts/phase4_kv_cache.png)"
        in markdown
    )
    assert (
        "![Quantization memory vs validation loss](../charts/phase4_quantization.png)"
        in markdown
    )
    assert (
        "![Speculative decoding throughput](../charts/phase4_speculative.png)"
        in markdown
    )
    assert (
        "![Triton attention latency vs sequence length](../charts/phase4_triton.png)"
        in markdown
    )
    assert "![Server throughput](../charts/phase4_server.png)" in markdown


def test_missing_input_raises_helpful_file_not_found(tmp_path):
    missing_path = tmp_path / "phase4_results.json"

    with pytest.raises(FileNotFoundError) as excinfo:
        build_report(
            missing_path,
            out_path=tmp_path / "out.md",
            chart_dir=tmp_path / "charts",
        )

    message = str(excinfo.value)
    assert str(missing_path) in message
    assert "python -m tiny_llm.benchmark" in message


def test_charts_skipped_when_matplotlib_unavailable(tmp_path, monkeypatch):
    results_path = _write_fixture(tmp_path, _results(hit=True))
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    out_path = tmp_path / "reports" / "phase4.md"
    chart_dir = tmp_path / "reports"

    markdown = build_report(
        results_path, out_path=out_path, chart_dir=chart_dir
    )

    assert out_path.is_file()
    assert "matplotlib" in markdown
    assert "Charts skipped" in markdown
    assert "![" not in markdown
    for heading in REQUIRED_HEADINGS:
        assert heading in markdown
    for name in CHART_NAMES:
        assert not (chart_dir / name).exists()


def test_cli_writes_outputs_and_prints_paths(tmp_path, capsys, monkeypatch):
    _stub_charts(monkeypatch)
    results_path = _write_fixture(tmp_path, _results(hit=True))
    out_path = tmp_path / "reports" / "phase4.md"
    chart_dir = tmp_path / "reports"

    rc = main(
        [
            "--results",
            str(results_path),
            "--out",
            str(out_path),
            "--chart-dir",
            str(chart_dir),
        ]
    )

    assert rc == 0
    captured = capsys.readouterr()
    assert str(out_path) in captured.out
    for name in CHART_NAMES:
        assert str(chart_dir / name) in captured.out
    assert out_path.is_file()
    assert (
        "![KV cache tokens/s by batch size](phase4_kv_cache.png)"
        in out_path.read_text(encoding="utf-8")
    )
