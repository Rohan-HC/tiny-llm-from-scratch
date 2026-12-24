"""Tests for the analytical roofline model."""

from __future__ import annotations

import json

import pytest

from tiny_llm.config import ModelConfig
from tiny_llm.roofline import (
    RooflineAssumptions,
    classify_bound,
    compute_roofline_case,
    main,
    model_parameter_breakdown,
    run_roofline_analysis,
)


def test_parameter_breakdown_matches_940k_model():
    cfg = ModelConfig()
    params = model_parameter_breakdown(cfg)
    assert params["total"] == 940800
    assert params["non_embedding"] == 793344
    assert params["token_embedding"] == 131072
    assert params["position_embedding"] == 16384
    assert params["per_layer"] == 198272

    rope_cfg = ModelConfig(pos_encoding="rope")
    rope_params = model_parameter_breakdown(rope_cfg)
    assert rope_params["total"] == 940800 - 16384
    assert rope_params["position_embedding"] == 0
    assert rope_params["non_embedding"] == 793344


def test_compute_roofline_case_hand_computed_tiny():
    cfg = ModelConfig(
        vocab_size=64,
        block_size=16,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )
    params = model_parameter_breakdown(cfg)
    assert params["total"] == 28032
    assert params["non_embedding"] == 28032 - 2048 - 512

    prefill = compute_roofline_case(cfg, 8, "prefill", bytes_per_value=4)
    assert prefill["flops_breakdown"]["linear_per_token"] == 53248
    assert prefill["flops_breakdown"]["bias_per_token"] == 576
    assert prefill["flops_breakdown"]["layernorm_per_token"] == 640
    assert prefill["flops_breakdown"]["per_token_total"] == 54464
    assert prefill["flops_breakdown"]["attention"] == 16384
    assert prefill["flops"] == 8 * 54464 + 16384
    assert prefill["bytes_breakdown"]["weights"] == 28032 * 4
    assert prefill["bytes_breakdown"]["kv_cache"] == 2 * 2 * 8 * 32 * 4
    assert prefill["bytes_breakdown"]["output_logits"] == 8 * 64 * 4
    assert prefill["bytes"] == 112128 + 4096 + 2048
    assert prefill["arithmetic_intensity"] == pytest.approx(
        prefill["flops"] / prefill["bytes"]
    )

    decode = compute_roofline_case(cfg, 8, "decode", bytes_per_value=4)
    assert decode["tokens"] == 1
    assert decode["flops_breakdown"]["attention"] == 2 * 4 * 8 * 32
    assert decode["flops"] == 54464 + 2048
    assert decode["bytes_breakdown"]["kv_cache"] == 2 * 2 * 9 * 32 * 4
    assert decode["bytes_breakdown"]["output_logits"] == 64 * 4
    assert decode["bytes"] == 112128 + 4608 + 256

    with_score = compute_roofline_case(
        cfg, 8, "prefill", bytes_per_value=4, include_score_traffic=True
    )
    assert with_score["bytes_breakdown"]["attention_scores"] == (
        3 * 2 * 2 * 8 * 8 * 4
    )
    assert with_score["bytes"] > prefill["bytes"]

    with pytest.raises(ValueError):
        compute_roofline_case(cfg, 8, "invalid")
    with pytest.raises(ValueError):
        compute_roofline_case(cfg, 0, "prefill")


def test_classify_bound_compute_and_memory():
    compute = classify_bound(1e12, 1e9, 9.0, 224.0)
    assert compute["ridge_point"] == pytest.approx(9.0 * 1000.0 / 224.0)
    assert compute["arithmetic_intensity"] == pytest.approx(1000.0)
    assert compute["bound"] == "compute"
    assert compute["theoretical_ms"] == pytest.approx(
        max(1e12 / 9e12, 1e9 / 224e9) * 1000.0
    )

    memory = classify_bound(1e9, 1e9, 9.0, 224.0)
    assert memory["arithmetic_intensity"] == pytest.approx(1.0)
    assert memory["bound"] == "memory"
    assert memory["theoretical_ms"] == pytest.approx(1e9 / 224e9 * 1000.0)


def test_roofline_assumptions_validation():
    with pytest.raises(ValueError):
        RooflineAssumptions(peak_fp32_tflops=0.0)
    with pytest.raises(ValueError):
        RooflineAssumptions(peak_fp16_tensor_tflops=-1.0)
    with pytest.raises(ValueError):
        RooflineAssumptions(bandwidth_gbs=0.0)


def test_run_roofline_analysis_940k(tmp_path):
    results_path = tmp_path / "roofline.json"
    report = run_roofline_analysis(
        model_config=ModelConfig(),
        seq_lens=(128, 512),
        results_path=results_path,
    )
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == report
    assert report["verdict"]
    summary = report["summary"]
    assert summary["params"] == 940800
    assert summary["non_embedding_params"] == 793344
    assert summary["ridge_point_fp32"] == pytest.approx(9.0 * 1000.0 / 224.0)
    assert summary["ridge_point_fp16_tensor"] == pytest.approx(
        72.0 * 1000.0 / 224.0
    )
    assert summary["decode_128_bound_fp32"] == "memory"
    assert summary["decode_512_bound_fp32"] == "memory"
    assert summary["decode_128_bound_fp16_tensor"] == "memory"
    assert summary["decode_512_bound_fp16_tensor"] == "memory"
    assert summary["prefill_128_bound_fp32"] == "compute"
    assert summary["prefill_512_bound_fp32"] == "compute"
    assert summary["prefill_128_bound_fp16_tensor"] == "memory"
    assert summary["prefill_512_bound_fp16_tensor"] == "compute"
    assert summary["prefill_128_bound_fp32_with_scores"] == "memory"
    assert summary["prefill_512_bound_fp32_with_scores"] == "memory"
    assert len(report["cases"]) == 4
    for case in report["cases"]:
        assert case["flops"] > 0
        assert case["fp32"]["bytes"] > 0
        assert case["fp16"]["bytes"] > 0
        assert case["fp32"]["theoretical_ms"] > 0
        assert case["fp32"]["theoretical_tokens_per_s"] > 0
        assert case["fp16"]["theoretical_tokens_per_s"] > 0
    assert report["assumptions"]["peak_fp32_tflops"] == 9.0
    assert report["assumptions"]["peak_fp16_tensor_tflops"] == 72.0
    assert report["assumptions"]["bandwidth_gbs"] == 224.0


def test_run_roofline_analysis_rope_config(tmp_path):
    results_path = tmp_path / "roofline_rope.json"
    report = run_roofline_analysis(
        model_config=ModelConfig(pos_encoding="rope"),
        seq_lens=(128,),
        results_path=results_path,
    )
    assert report["summary"]["params"] == 940800 - 16384
    assert report["summary"]["position_embedding_params"] == 0
    assert report["summary"]["non_embedding_params"] == 793344


def test_main_cli_writes_json(tmp_path):
    results_path = tmp_path / "cli_roofline.json"
    code = main(
        [
            "--checkpoint", str(tmp_path / "missing.pt"),
            "--seq-lens", "128,512",
            "--results", str(results_path),
        ]
    )
    assert code == 0
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded["summary"]["params"] == 940800
    assert loaded["model"]["checkpoint_used"] is None
    assert len(loaded["cases"]) == 4
