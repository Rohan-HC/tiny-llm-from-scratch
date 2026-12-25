"""Tests for the profiling module: torch.profiler, Nsight wrappers, nvidia-smi."""

from __future__ import annotations

import json

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from tiny_llm.config import ModelConfig
from tiny_llm.profiling import (
    decode_session_flops,
    detect_profiling_tools,
    main,
    nvidia_smi_snapshot,
    probe_tool,
    profile_function,
    run_ncu_profile,
    run_nsys_profile,
    run_profiling_suite,
    summarize_profile,
)

CUDA_AVAILABLE = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is not available")
MAX_TRACE_BYTES = 5 * 1024 * 1024


def test_probe_tool_missing():
    info = probe_tool("definitely-not-a-real-profiling-tool-xyz")
    assert info["available"] is False
    assert info["path"] is None
    assert "definitely-not-a-real-profiling-tool-xyz" in info["error"]


def test_detect_profiling_tools():
    tools = detect_profiling_tools()
    for name in ("nsys", "ncu", "nvidia_smi", "torch_profiler"):
        assert name in tools
    assert tools["torch_profiler"]["available"] is True
    assert tools["torch_profiler"]["torch_version"] == torch.__version__
    for name in ("nsys", "ncu", "nvidia_smi"):
        entry = tools[name]
        assert isinstance(entry["available"], bool)
        if entry["available"]:
            assert entry["path"]
            assert entry["error"] is None
        else:
            assert isinstance(entry["error"], str) and entry["error"]


def test_run_nsys_profile_unavailable(tmp_path):
    if probe_tool("nsys")["available"]:
        pytest.skip("nsys is installed; unavailable-path test does not apply")
    out = tmp_path / "profile.nsys-rep"
    result = run_nsys_profile(["python", "-c", "print('hi')"], out)
    assert result["available"] is False
    assert result["tool"] == "nsys"
    assert "nsys" in result["error"]
    assert result["output_path"] == str(out)
    assert result["command"] == ["python", "-c", "print('hi')"]
    assert not out.exists()


def test_run_ncu_profile_unavailable(tmp_path):
    if probe_tool("ncu")["available"]:
        pytest.skip("ncu is installed; unavailable-path test does not apply")
    out = tmp_path / "profile.ncu-rep"
    result = run_ncu_profile(
        ["python", "-c", "print('hi')"], out, metrics=["sm__cycles_elapsed.avg"]
    )
    assert result["available"] is False
    assert result["tool"] == "ncu"
    assert "ncu" in result["error"]
    assert result["output_path"] == str(out)
    assert not out.exists()


def test_nvidia_smi_snapshot():
    snap = nvidia_smi_snapshot()
    assert isinstance(snap["available"], bool)
    if snap["available"]:
        assert snap["gpus"], "nvidia-smi reported no GPUs"
        gpu = snap["gpus"][0]
        assert isinstance(gpu["name"], str) and gpu["name"]
        assert "utilization_gpu_pct" in gpu
        assert "memory_used_mb" in gpu
        assert "memory_total_mb" in gpu
    else:
        assert isinstance(snap["error"], str) and snap["error"]


def test_summarize_profile_cpu():
    a = torch.randn(64, 64)
    b = torch.randn(64, 64)
    # Include CUDA activity when a GPU exists: a CPU-only profiler session
    # initializes Kineto without CUDA on this PyTorch/Windows build, which
    # would break CUDA capture for later sessions in the same process.
    activities = [ProfilerActivity.CPU]
    if CUDA_AVAILABLE:
        activities.append(ProfilerActivity.CUDA)
    with profile(
        activities=activities,
        profile_memory=True,
        record_shapes=False,
        with_stack=False,
    ) as prof:
        for _ in range(3):
            c = a @ b
    summary = summarize_profile(prof, top_n=5)
    assert summary["total_cpu_time_ms"] > 0
    assert summary["total_cuda_time_ms"] == 0
    assert summary["top_cuda_kernels"] == []
    assert summary["top_cpu_ops"]
    assert len(summary["top_cpu_ops"]) <= 5
    for row in summary["top_cpu_ops"]:
        assert row["calls"] >= 1
        assert row["cpu_time_ms"] > 0


def test_profile_function_cpu_with_trace(tmp_path):
    a = torch.randn(64, 64)
    b = torch.randn(64, 64)
    trace_path = tmp_path / "cpu_trace.json"
    result = profile_function(
        lambda: a @ b,
        warmup=1,
        iters=2,
        trace_path=trace_path,
        top_n=5,
    )
    assert result["wall_ms_per_call"] > 0
    assert result["top_cpu_ops"]
    assert result["top_cuda_kernels"] == []
    # CUDA activity is requested whenever a GPU exists (to keep Kineto's CUDA
    # capture enabled), so CUPTI may allocate a few MB even for a CPU function.
    assert result["memory"]["peak_allocated_mb"] >= 0.0
    assert result["memory"]["peak_delta_mb"] >= 0.0
    assert trace_path.exists()
    assert result["trace"]["path"] == str(trace_path)
    assert result["trace"]["size_bytes"] == trace_path.stat().st_size
    assert 0 < result["trace"]["size_bytes"] <= MAX_TRACE_BYTES
    loaded = json.loads(trace_path.read_text(encoding="utf-8"))
    assert "traceEvents" in loaded
    assert isinstance(loaded["traceEvents"], list)


def test_decode_session_flops():
    cfg = ModelConfig(
        vocab_size=64,
        block_size=32,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )
    info = decode_session_flops(cfg, prompt_len=8, new_tokens=4)
    assert info["decode_steps"] == 3
    assert info["prefill_flops"] > 0
    assert info["decode_flops"] > 0
    assert info["total_flops"] == info["prefill_flops"] + info["decode_flops"]
    single = decode_session_flops(cfg, prompt_len=8, new_tokens=1)
    assert single["decode_steps"] == 0
    assert single["decode_flops"] == 0
    assert single["total_flops"] == single["prefill_flops"]


def test_run_profiling_suite_cpu_fallback(tmp_path):
    trace_path = tmp_path / "trace.json"
    results_path = tmp_path / "results.json"
    report = run_profiling_suite(
        checkpoint=tmp_path / "missing.pt",
        device="cpu",
        prefill_len=16,
        prompt_len=8,
        new_tokens=2,
        attn_seq_len=32,
        warmup=1,
        iters=2,
        trace_path=trace_path,
        results_path=results_path,
    )
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == report
    assert report["blocked"] is True
    assert "CUDA" in report["blocker"]
    assert report["verdict"].startswith("blocked")
    summary = report["summary"]
    assert summary["cuda_available"] is False
    assert summary["device_name"] == "cpu"
    assert summary["checkpoint_used"] is None
    assert summary["prefill"]["latency_ms"] > 0
    assert summary["prefill"]["tokens_per_s"] > 0
    assert summary["prefill"]["achieved_tflops"] > 0
    assert summary["generate"]["latency_ms"] > 0
    assert summary["generate"]["tokens_per_s"] > 0
    assert summary["generate"]["decode_steps"] == 1
    assert summary["attention_kernel"]["available"] is False
    assert "CUDA" in summary["attention_kernel"]["error"]
    assert summary["top_cuda_kernels"] == []
    assert summary["tools"]["torch_profiler"]["available"] is True
    assert summary["nsight_wrappers"]["nsys"]["available"] is False
    assert summary["nsight_wrappers"]["ncu"]["available"] is False
    assert "nsys" in summary["nsight_wrappers"]["nsys"]["error"]
    assert "ncu" in summary["nsight_wrappers"]["ncu"]["error"]
    assert trace_path.exists()
    assert 0 < summary["trace"]["size_bytes"] <= MAX_TRACE_BYTES
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    assert "traceEvents" in trace
    assert report["profiles"]["model_prefill"]["top_cpu_ops"]
    assert report["profiles"]["model_generate"]["top_cpu_ops"]
    assert report["caveats"]


@requires_cuda
def test_run_profiling_suite_cuda(tmp_path):
    trace_path = tmp_path / "trace.json"
    results_path = tmp_path / "results.json"
    report = run_profiling_suite(
        checkpoint=tmp_path / "missing.pt",
        device="cuda",
        prefill_len=32,
        prompt_len=16,
        new_tokens=4,
        attn_batch=1,
        attn_heads=4,
        attn_seq_len=128,
        attn_head_dim=64,
        warmup=1,
        iters=2,
        trace_path=trace_path,
        results_path=results_path,
    )
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == report
    assert report["blocked"] is False
    summary = report["summary"]
    assert summary["cuda_available"] is True
    assert summary["prefill"]["latency_ms"] > 0
    assert summary["prefill"]["tokens_per_s"] > 0
    assert summary["prefill"]["achieved_tflops"] > 0
    assert summary["generate"]["latency_ms"] > 0
    assert summary["generate"]["tokens_per_s"] > 0
    assert summary["generate"]["decode_steps"] == 3
    assert summary["top_cuda_kernels"]
    for kernel in summary["top_cuda_kernels"]:
        assert kernel["name"]
        assert kernel["calls"] >= 1
        assert kernel["cuda_time_ms"] > 0
        assert 0 <= kernel["pct_cuda_time"] <= 100.0
    assert summary["memory"]["allocator"]["max_allocated_mb"] > 0
    assert summary["memory"]["allocator"]["device_total_mb"] > 0
    assert summary["memory"]["model_params"] > 0
    assert summary["memory"]["generate_kv_cache_bytes"] > 0

    attention = summary["attention_kernel"]
    assert attention["available"] is True
    triton_entry = attention["backends"]["triton"]
    assert triton_entry["available"] is True
    assert triton_entry["latency_ms"] > 0
    assert triton_entry["achieved_tflops"] > 0
    assert triton_entry["top_cuda_kernels"]
    assert any(
        "flash_attn" in kernel["name"] for kernel in triton_entry["top_cuda_kernels"]
    )
    mem_entry = attention["backends"]["sdpa_mem_efficient"]
    assert mem_entry["available"] is True
    assert mem_entry["latency_ms"] > 0
    assert attention["speedup_triton_vs_mem_efficient"] > 0

    assert trace_path.exists()
    assert 0 < summary["trace"]["size_bytes"] <= MAX_TRACE_BYTES
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    assert "traceEvents" in trace
    assert any(
        event.get("cat") == "kernel" for event in trace["traceEvents"]
    ), "expected CUDA kernel events in the chrome trace"
    assert summary["nvidia_smi"]["before"]["available"] in (True, False)
    assert summary["nvidia_smi"]["during"]["available"] in (True, False)
    assert report["caveats"]


def test_main_cli_cpu(tmp_path):
    trace_path = tmp_path / "cli_trace.json"
    results_path = tmp_path / "cli_results.json"
    code = main(
        [
            "--device",
            "cpu",
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--prefill-len",
            "8",
            "--prompt-len",
            "4",
            "--new-tokens",
            "2",
            "--attn-seq-len",
            "16",
            "--warmup",
            "1",
            "--iters",
            "1",
            "--trace",
            str(trace_path),
            "--results",
            str(results_path),
        ]
    )
    assert code == 0
    assert results_path.exists()
    assert trace_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded["blocked"] is True
