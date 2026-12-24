"""Tests for the Phase 9 quantized KV cache (int8 / packed int4)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tiny_llm.config import ModelConfig
from tiny_llm.kv_cache import KVCache, decode_step, generate_cached, prefill
from tiny_llm.kv_quant import (
    QuantizedKVCache,
    build_parser,
    decode_step_quantized,
    dequantize_per_head_token,
    evaluate_val_loss,
    generate_quantized,
    main,
    prefill_quantized,
    quantize_per_head_token,
    quantized_forward,
    run_kv_quant_benchmark,
)
from tiny_llm.model import GPT


@pytest.fixture
def cfg():
    return ModelConfig(
        vocab_size=64,
        block_size=32,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )


@pytest.fixture
def model(cfg):
    torch.manual_seed(0)
    m = GPT(cfg)
    m.eval()
    return m


def _write_val_bin(path: Path, n_tokens: int = 512, vocab_size: int = 64) -> Path:
    generator = torch.Generator().manual_seed(123)
    tokens = torch.randint(0, vocab_size, (n_tokens,), generator=generator)
    np.asarray(tokens.numpy(), dtype=np.uint16).tofile(path)
    return path


def test_quantize_dequantize_int8_int4_error_bounds():
    torch.manual_seed(0)
    x = torch.randn(3, 4, 5, 32)
    for bits in (8, 4):
        q, scale = quantize_per_head_token(x, bits)
        assert scale.shape == x.shape[:-1]
        assert scale.dtype == torch.float32
        if bits == 8:
            assert q.dtype == torch.int8
            assert q.shape == x.shape
            assert int(q.min()) >= -127 and int(q.max()) <= 127
        else:
            assert q.dtype == torch.uint8
            assert q.shape == (3, 4, 5, 16)
        restored = dequantize_per_head_token(q, scale, bits, head_dim=32)
        assert restored.shape == x.shape
        assert restored.dtype == torch.float32
        max_error = float((restored - x).abs().max().item())
        assert max_error <= float(scale.max().item()) / 2.0 + 1e-5


def test_quantize_zero_and_odd_head_dim():
    zeros = torch.zeros(2, 3, 4, 8)
    for bits in (8, 4):
        q, scale = quantize_per_head_token(zeros, bits)
        assert torch.all(scale > 0)
        restored = dequantize_per_head_token(q, scale, bits, head_dim=8)
        assert torch.allclose(restored, zeros)

    torch.manual_seed(1)
    odd = torch.randn(2, 3, 5)
    q, scale = quantize_per_head_token(odd, bits=4)
    assert q.shape == (2, 3, 3)
    restored = dequantize_per_head_token(q, scale, bits=4, head_dim=5)
    assert restored.shape == odd.shape
    assert float((restored - odd).abs().max().item()) <= float(scale.max()) / 2 + 1e-5


def test_quantize_validation():
    x = torch.randn(2, 4)
    with pytest.raises(ValueError):
        quantize_per_head_token(x, bits=3)
    with pytest.raises(ValueError):
        quantize_per_head_token(x, bits=True)
    with pytest.raises(ValueError):
        quantize_per_head_token(torch.tensor(1.0), bits=8)
    with pytest.raises(ValueError):
        quantize_per_head_token(torch.zeros(2, 0), bits=8)
    q8, s8 = quantize_per_head_token(x, bits=8)
    with pytest.raises(ValueError):
        dequantize_per_head_token(q8.to(torch.int16), s8, bits=8)
    with pytest.raises(ValueError):
        dequantize_per_head_token(q8, s8[:1], bits=8)
    with pytest.raises(ValueError):
        dequantize_per_head_token(q8, s8, bits=8, head_dim=3)
    q4, s4 = quantize_per_head_token(x, bits=4)
    with pytest.raises(ValueError):
        dequantize_per_head_token(q4.to(torch.int8), s4, bits=4)
    with pytest.raises(ValueError):
        dequantize_per_head_token(q4, s4, bits=4, head_dim=5)


def test_quantized_cache_shapes_memory_reset_truncate(model, cfg):
    head_dim = cfg.n_embd // cfg.n_head
    for bits, packed_dim, q_dtype in (
        (8, head_dim, torch.int8),
        (4, head_dim // 2, torch.uint8),
    ):
        cache = QuantizedKVCache(
            cfg.n_layer,
            cfg.n_head,
            head_dim,
            max_len=16,
            batch_size=3,
            bits=bits,
        )
        assert cache.bits == bits
        assert cache.qmax == (127 if bits == 8 else 7)
        assert len(cache.k) == cfg.n_layer
        assert len(cache.v) == cfg.n_layer
        assert cache.k[0].shape == (3, cfg.n_head, 16, packed_dim)
        assert cache.k[0].dtype == q_dtype
        assert cache.k_scale[0].shape == (3, cfg.n_head, 16)
        assert cache.k_scale[0].dtype == torch.float32
        assert cache.length.tolist() == [0, 0, 0]
        expected_data = (
            2
            * cfg.n_layer
            * 3
            * cfg.n_head
            * 16
            * packed_dim
            * cache.k[0].element_size()
        )
        expected_scale = 2 * cfg.n_layer * 3 * cfg.n_head * 16 * 4
        assert cache.data_bytes() == expected_data
        assert cache.scale_bytes() == expected_scale
        assert cache.memory_bytes() == expected_data + expected_scale

        cache.length.copy_(torch.tensor([5, 7, 9]))
        cache.reset(1)
        assert cache.length.tolist() == [5, 0, 9]
        cache.reset([0, 2])
        assert cache.length.tolist() == [0, 0, 0]
        cache.length.copy_(torch.tensor([3, 4, 5]))
        cache.reset(torch.tensor([2]))
        assert cache.length.tolist() == [3, 4, 0]
        cache.reset()
        assert cache.length.tolist() == [0, 0, 0]

        cache.length.copy_(torch.tensor([10, 12, 14]))
        cache.truncate([4, 5, 6])
        assert cache.length.tolist() == [4, 5, 6]
        cache.truncate(torch.tensor([1, 2, 3]))
        assert cache.length.tolist() == [1, 2, 3]
        cache.truncate(2)
        assert cache.length.tolist() == [2, 2, 2]
        with pytest.raises(ValueError):
            cache.truncate([0, 0, 17])
        with pytest.raises(ValueError):
            cache.truncate([-1, 0, 0])
        with pytest.raises(ValueError):
            cache.truncate([1, 2])

    with pytest.raises(ValueError):
        QuantizedKVCache(0, 2, 8, 16)
    with pytest.raises(ValueError):
        QuantizedKVCache(2, 2, 8, 0)
    with pytest.raises(ValueError):
        QuantizedKVCache(2, 2, 8, 16, bits=3)
    with pytest.raises(ValueError):
        QuantizedKVCache.for_model(model, bits=2)

    default_cache = QuantizedKVCache.for_model(model, bits=8)
    assert default_cache.max_len == cfg.block_size
    assert default_cache.batch_size == 1
    assert default_cache.device == torch.device("cpu")
    assert default_cache.dtype == torch.float32
    assert default_cache.memory_bytes() < KVCache.for_model(model).memory_bytes()


def test_quantized_cache_write_read_and_validation(model, cfg):
    torch.manual_seed(2)
    head_dim = cfg.n_embd // cfg.n_head
    cache = QuantizedKVCache.for_model(
        model, max_len=16, batch_size=2, bits=8
    )
    k = torch.randn(2, cfg.n_head, 4, head_dim)
    v = torch.randn(2, cfg.n_head, 4, head_dim)
    positions = torch.arange(4).expand(2, 4)
    cache.write(0, positions, k, v)
    read_k, read_v = cache.read(0, upto=4)
    assert read_k.shape == (2, cfg.n_head, 4, head_dim)
    assert read_v.shape == (2, cfg.n_head, 4, head_dim)
    assert float((read_k - k).abs().max()) < 0.05
    assert float((read_v - v).abs().max()) < 0.05

    with pytest.raises(ValueError):
        cache.write(2, positions, k, v)
    with pytest.raises(ValueError):
        cache.write(0, positions, k[:, :, :2], v[:, :, :2])
    with pytest.raises(ValueError):
        cache.write(0, positions[:, :2], k, v)
    with pytest.raises(ValueError):
        cache.write(0, torch.full((2, 4), 16), k, v)
    with pytest.raises(ValueError):
        cache.read(2)
    with pytest.raises(ValueError):
        cache.read(0, upto=17)


def test_quantized_forward_matches_fp32_within_error(model, cfg):
    torch.manual_seed(3)
    idx = torch.randint(0, cfg.vocab_size, (2, 12))
    ref_logits, _ = model(idx)
    for bits, tolerance in ((8, 0.05), (4, 0.5)):
        cache = QuantizedKVCache.for_model(
            model, max_len=cfg.block_size, batch_size=2, bits=bits
        )
        logits, loss = quantized_forward(model, idx, cache, targets=idx)
        assert loss is not None and torch.isfinite(loss)
        assert logits.shape == ref_logits.shape
        max_diff = float((logits - ref_logits).abs().max().item())
        assert max_diff < tolerance
        top1 = float(
            (logits.argmax(-1) == ref_logits.argmax(-1)).float().mean().item()
        )
        assert top1 > 0.9
        assert cache.length.tolist() == [12, 12]

    with pytest.raises(TypeError):
        quantized_forward(
            model,
            idx,
            KVCache.for_model(model, max_len=cfg.block_size, batch_size=2),
        )
    cache = QuantizedKVCache.for_model(model, max_len=cfg.block_size, batch_size=1)
    with pytest.raises(ValueError):
        quantized_forward(model, idx, cache)
    with pytest.raises(ValueError):
        quantized_forward(
            model,
            idx,
            QuantizedKVCache.for_model(
                model, max_len=cfg.block_size, batch_size=2
            ),
            positions=torch.full((2, 12), cfg.block_size),
        )


def test_prefill_decode_step_quantized(model, cfg):
    torch.manual_seed(4)
    idx = torch.randint(0, cfg.vocab_size, (2, 10))
    cache = QuantizedKVCache.for_model(
        model, max_len=cfg.block_size, batch_size=2, bits=8
    )
    logits = prefill_quantized(model, idx[:, :5], cache)
    ref, _ = model(idx[:, :5])
    assert torch.allclose(logits, ref[:, -1, :], atol=0.05)
    assert cache.length.tolist() == [5, 5]
    for t in range(5, 10):
        step_logits = decode_step_quantized(model, idx[:, t], cache)
        ref, _ = model(idx[:, : t + 1])
        assert torch.allclose(step_logits, ref[:, -1, :], atol=0.1)
        assert cache.length.tolist() == [t + 1, t + 1]

    cache1 = QuantizedKVCache.for_model(
        model, max_len=cfg.block_size, batch_size=1
    )
    with pytest.raises(ValueError):
        prefill_quantized(model, idx, cache1)
    with pytest.raises(ValueError):
        decode_step_quantized(model, idx[0], cache1)
    with pytest.raises(ValueError):
        prefill_quantized(model, idx[:1, :0], cache1)
    with pytest.raises(ValueError):
        decode_step_quantized(model, idx[0], cache1)


def test_generate_quantized_matches_fp32_greedy_tiny(model, cfg):
    torch.manual_seed(5)
    idx = torch.randint(0, cfg.vocab_size, (2, 5))
    expected = generate_cached(model, idx, max_new_tokens=8, temperature=0.0)
    for bits in (8, 4):
        actual = generate_quantized(
            model, idx, max_new_tokens=8, bits=bits, temperature=0.0
        )
        assert actual.shape == expected.shape
        assert torch.equal(actual, expected)

    zero = generate_quantized(model, idx, max_new_tokens=0, bits=8)
    assert torch.equal(zero, idx)
    with pytest.raises(ValueError):
        generate_quantized(
            model,
            idx,
            max_new_tokens=cfg.block_size - 5 + 1,
            bits=8,
            temperature=0.0,
        )
    with pytest.raises(ValueError):
        generate_quantized(model, idx, max_new_tokens=4, bits=3)
    with pytest.raises(ValueError):
        generate_quantized(
            model, idx, max_new_tokens=4, bits=8, eos_id=cfg.vocab_size
        )
    with pytest.raises(ValueError):
        generate_quantized(model, idx[0], max_new_tokens=4, bits=8)

    torch.manual_seed(6)
    a = generate_quantized(
        model, idx, max_new_tokens=6, bits=8, temperature=0.8, top_k=10, top_p=0.9
    )
    torch.manual_seed(6)
    b = generate_quantized(
        model, idx, max_new_tokens=6, bits=8, temperature=0.8, top_k=10, top_p=0.9
    )
    assert torch.equal(a, b)

    zero_model = GPT(cfg)
    with torch.no_grad():
        for param in zero_model.parameters():
            param.zero_()
    zero_model.eval()
    out = generate_quantized(
        zero_model, idx, max_new_tokens=4, bits=8, temperature=0.0, eos_id=0
    )
    assert out.shape == (2, 6)
    assert torch.equal(out[:, 5:], torch.zeros(2, 1, dtype=torch.long))


def test_evaluate_val_loss_tiny_and_blocked(model, tmp_path):
    val_path = _write_val_bin(tmp_path / "val.bin", n_tokens=512)
    results = {}
    for bits, name in ((0, "fp32"), (8, "int8"), (4, "int4")):
        entry = evaluate_val_loss(
            model,
            val_path,
            bits=bits,
            device="cpu",
            batch_size=2,
            max_batches=2,
            block_size=16,
            seed=1337,
        )
        assert entry["n_tokens"] == 2 * 2 * 16
        assert entry["n_batches"] == 2
        assert entry["loss"] > 0
        assert entry["perplexity"] > 1
        assert len(entry["batch_losses"]) == 2
        results[name] = entry
    assert abs(results["int8"]["loss"] - results["fp32"]["loss"]) < 0.1
    assert abs(results["int4"]["loss"] - results["fp32"]["loss"]) < 0.5

    blocked = evaluate_val_loss(
        model,
        tmp_path / "missing.bin",
        bits=8,
        device="cpu",
        batch_size=2,
        max_batches=1,
        block_size=16,
    )
    assert blocked["blocked"] is True
    assert "missing.bin" in blocked["blocker"]

    with pytest.raises(ValueError):
        evaluate_val_loss(
            model, val_path, bits=3, device="cpu", batch_size=1, max_batches=1
        )
    with pytest.raises(ValueError):
        evaluate_val_loss(
            model,
            val_path,
            bits=8,
            device="cpu",
            batch_size=0,
            max_batches=1,
        )
    with pytest.raises(ValueError):
        evaluate_val_loss(
            model,
            val_path,
            bits=8,
            device="cpu",
            batch_size=1,
            max_batches=1,
            block_size=model.cfg.block_size + 1,
        )


def test_run_kv_quant_benchmark_tiny_schema(model, tmp_path):
    val_path = _write_val_bin(tmp_path / "val.bin", n_tokens=512)
    results_path = tmp_path / "kv_quant.json"
    results = run_kv_quant_benchmark(
        checkpoint="tiny",
        tokenizer_path="tiny-tokenizer",
        val_bin=val_path,
        device="cpu",
        batch_size=2,
        max_batches=2,
        block_size=16,
        prompt_tokens=4,
        new_tokens=4,
        num_prompts=2,
        speed_iters=1,
        seed=1337,
        results_path=results_path,
        model=model,
    )
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == results
    assert isinstance(results["verdict"], str) and results["verdict"]
    assert set(results) == {
        "verdict",
        "summary",
        "config",
        "memory",
        "validation",
        "generation",
        "decode_speed",
        "notes",
    }
    summary = results["summary"]
    assert summary["device"] == "cpu"
    assert summary["kv_memory_fp32_bytes"] > summary["kv_memory_int8_bytes"]
    assert summary["kv_memory_int8_bytes"] > summary["kv_memory_int4_bytes"]
    assert summary["int8_memory_reduction"] > 1.0
    assert summary["int4_memory_reduction"] > summary["int8_memory_reduction"]
    assert summary["val_loss_fp32"] > 0
    assert summary["val_loss_int8"] > 0
    assert summary["val_loss_int4"] > 0
    assert 0.0 <= summary["int8_greedy_match_rate"] <= 1.0
    assert 0.0 <= summary["int4_greedy_match_rate"] <= 1.0
    assert summary["decode_tps_fp32"] > 0
    assert summary["decode_tps_int8"] > 0
    assert summary["decode_tps_int4"] > 0
    assert results["memory"]["fp32"]["reduction_vs_fp32"] == 1.0
    assert results["memory"]["int8"]["scale_bytes"] > 0
    assert results["memory"]["int4"]["scale_bytes"] > 0
    assert results["validation"]["fp32"]["n_tokens"] == 2 * 2 * 16
    assert results["generation"]["int8"]["n_prompts"] == 2
    assert results["generation"]["prompt_source"] == "val.bin"
    assert len(results["generation"]["int8"]["per_prompt"]) == 2
    assert results["decode_speed"]["fp32"]["speed_vs_fp32"] == 1.0
    assert results["decode_speed"]["int8"]["iters"] == 1


def test_run_kv_quant_benchmark_validation_blocked(model, tmp_path):
    results_path = tmp_path / "blocked.json"
    results = run_kv_quant_benchmark(
        checkpoint="tiny",
        tokenizer_path="tiny-tokenizer",
        val_bin=tmp_path / "missing_val.bin",
        device="cpu",
        batch_size=2,
        max_batches=1,
        block_size=16,
        prompt_tokens=4,
        new_tokens=4,
        num_prompts=1,
        speed_iters=1,
        seed=1337,
        results_path=results_path,
        model=model,
    )
    assert results_path.exists()
    assert results["summary"]["validation_blocked"] is True
    assert "missing_val.bin" in results["summary"]["validation_blocker"]
    assert results["validation"]["fp32"]["blocked"] is True
    assert results["validation"]["int8"]["blocked"] is True
    assert results["validation"]["int4"]["blocked"] is True
    assert results["generation"]["prompt_source"] == "random"
    assert results["summary"]["val_loss_fp32"] is None
    assert "blocked" in results["verdict"]


def test_build_parser_defaults_and_flags():
    parser = build_parser()
    args = parser.parse_args([])
    assert args.checkpoint == "checkpoints/phase2/clean/best.pt"
    assert args.tokenizer == "data/phase2/tokenizer.json"
    assert args.val_bin == "data/phase2/clean/val.bin"
    assert args.device == "auto"
    assert args.batch_size == 32
    assert args.max_batches == 50
    assert args.block_size is None
    assert args.prompt_tokens == 16
    assert args.new_tokens == 64
    assert args.num_prompts == 8
    assert args.speed_iters == 5
    assert args.seed == 1337
    assert args.results == "reports/phase9_kv_quant_results.json"
    args = parser.parse_args(
        [
            "--checkpoint",
            "ckpt.pt",
            "--val-bin",
            "val.bin",
            "--device",
            "cpu",
            "--batch-size",
            "4",
            "--max-batches",
            "2",
            "--block-size",
            "16",
            "--prompt-tokens",
            "8",
            "--new-tokens",
            "4",
            "--num-prompts",
            "2",
            "--speed-iters",
            "1",
            "--seed",
            "9",
            "--results",
            "out.json",
        ]
    )
    assert args.checkpoint == "ckpt.pt"
    assert args.val_bin == "val.bin"
    assert args.device == "cpu"
    assert args.batch_size == 4
    assert args.max_batches == 2
    assert args.block_size == 16
    assert args.prompt_tokens == 8
    assert args.new_tokens == 4
    assert args.num_prompts == 2
    assert args.speed_iters == 1
    assert args.seed == 9
    assert args.results == "out.json"


def test_main_tiny_checkpoint(cfg, tmp_path):
    torch.manual_seed(0)
    model = GPT(cfg).eval()
    checkpoint_path = tmp_path / "best.pt"
    torch.save(
        {"model": model.state_dict(), "model_config": cfg.__dict__},
        checkpoint_path,
    )
    val_path = _write_val_bin(tmp_path / "val.bin", n_tokens=512)
    results_path = tmp_path / "results.json"
    code = main(
        [
            "--checkpoint",
            str(checkpoint_path),
            "--val-bin",
            str(val_path),
            "--device",
            "cpu",
            "--batch-size",
            "2",
            "--max-batches",
            "1",
            "--block-size",
            "16",
            "--prompt-tokens",
            "4",
            "--new-tokens",
            "4",
            "--num-prompts",
            "1",
            "--speed-iters",
            "1",
            "--seed",
            "1337",
            "--results",
            str(results_path),
        ]
    )
    assert code == 0
    assert results_path.exists()
    results = json.loads(results_path.read_text(encoding="utf-8"))
    assert results["summary"]["device"] == "cpu"
    assert results["summary"]["kv_memory_int8_bytes"] < results["summary"]["kv_memory_fp32_bytes"]


def test_main_blocked_writes_json(tmp_path):
    results_path = tmp_path / "blocked.json"
    with pytest.raises(SystemExit):
        main(
            [
                "--checkpoint",
                str(tmp_path / "missing.pt"),
                "--val-bin",
                str(tmp_path / "missing.bin"),
                "--device",
                "cpu",
                "--results",
                str(results_path),
            ]
        )
    assert results_path.exists()
    results = json.loads(results_path.read_text(encoding="utf-8"))
    assert results["blocked"] is True
    assert "missing.pt" in results["blocker"]
    assert results["verdict"].startswith("blocked:")
    assert results["summary"]["blocked"] is True


def test_synthetic_checkpoint_smoke(tmp_path):
    cfg = ModelConfig(
        vocab_size=64,
        block_size=128,
        n_layer=4,
        n_head=4,
        n_embd=128,
        dropout=0.0,
    )
    torch.manual_seed(0)
    model = GPT(cfg).eval()
    checkpoint = tmp_path / "best.pt"
    torch.save(
        {"model": model.state_dict(), "model_config": cfg.__dict__},
        checkpoint,
    )
    val_bin = _write_val_bin(tmp_path / "val.bin", n_tokens=512, vocab_size=64)
    results_path = tmp_path / "real_kv_quant.json"
    results = run_kv_quant_benchmark(
        checkpoint=checkpoint,
        val_bin=val_bin,
        device="cpu",
        batch_size=1,
        max_batches=1,
        block_size=16,
        prompt_tokens=4,
        new_tokens=4,
        num_prompts=1,
        speed_iters=1,
        seed=1337,
        results_path=results_path,
    )
    assert results_path.exists()
    summary = results["summary"]
    assert summary["kv_memory_fp32_bytes"] == 524288
    assert summary["kv_memory_int8_bytes"] == 147456
    assert summary["kv_memory_int4_bytes"] == 81920
    assert summary["val_loss_fp32"] > 0
    assert summary["val_loss_int8"] > 0
    assert summary["val_loss_int4"] > 0
    assert summary["decode_tps_fp32"] > 0
