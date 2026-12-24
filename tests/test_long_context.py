"""Tests for the needle-in-a-haystack / lost-in-the-middle evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tiny_llm.long_context import (
    DEPTH_LABELS,
    DEPTHS,
    QUERY_TEXT,
    _TokenStream,
    _sample_training_batch,
    build_needle_task,
    evaluate_depth_curve,
    main,
    run_long_context_eval,
)
from tiny_llm.tokenizer import BPETokenizer

_NEEDLE_WORDS = (
    "cat dog ball tree star sun book bird fish red blue happy "
    "house car toy cake bear friend mom dad Lily Tom Anna Ben"
)
_TOKENIZER_TEXT = (
    (_NEEDLE_WORDS + ". ") * 20
    + ("The secret word is " + _NEEDLE_WORDS + ". ") * 5
)


@pytest.fixture(scope="module")
def tokenizer_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("tokenizer") / "tokenizer.json"
    tokenizer = BPETokenizer.train(_TOKENIZER_TEXT, vocab_size=360)
    tokenizer.save(path)
    return path


@pytest.fixture(scope="module")
def tokenizer(tokenizer_path):
    return BPETokenizer.load(tokenizer_path)


def _write_tokens(
    path: Path, count: int = 4096, seed: int = 0, vocab_size: int = 1024
) -> None:
    rng = np.random.default_rng(seed)
    tokens = rng.integers(0, vocab_size, size=count, dtype=np.uint16)
    tokens.tofile(path)


def test_build_needle_task_and_context(tokenizer):
    task = build_needle_task(tokenizer, context_tokens=224, max_words=8)
    assert len(task.words) == 8
    assert len(task.word_tokens) == 8
    assert task.query_tokens == [int(t) for t in tokenizer.encode(QUERY_TEXT)]
    assert task.needle_length == len(task.query_tokens) + 2
    assert task.haystack_tokens == 224 - task.needle_length - len(task.query_tokens)
    assert task.haystack_tokens >= 16

    haystack = list(range(100, 100 + task.haystack_tokens))
    for depth in DEPTHS:
        context = task.build_context(haystack, 0, depth)
        assert len(context) == 224
        assert context[-len(task.query_tokens) :] == task.query_tokens
        needle = task.needle_tokens(0)
        position = int(round(depth * task.haystack_tokens))
        assert context[position : position + len(needle)] == needle
        assert context[:position] == haystack[:position]
        assert context[position + len(needle) : -len(task.query_tokens)] == (
            haystack[position:]
        )
    with pytest.raises(ValueError):
        task.build_context(haystack, 0, 1.5)
    with pytest.raises(ValueError):
        task.build_context(haystack[:-1], 0, 0.5)


def test_sample_training_batch_shapes_and_answer_target(tokenizer, tmp_path):
    task = build_needle_task(tokenizer, context_tokens=64, max_words=4)
    path = tmp_path / "train.bin"
    _write_tokens(path, count=2048, seed=1, vocab_size=tokenizer.vocab_size)
    stream = _TokenStream(path)
    generator = torch.Generator().manual_seed(123)
    x, y, needle_mask, answers = _sample_training_batch(
        task, stream, batch_size=8, plain_fraction=0.5, generator=generator,
        device=torch.device("cpu"),
    )
    assert x.shape == (8, 64)
    assert y.shape == (8, 64)
    assert needle_mask.shape == (8,)
    assert answers.shape == (8,)
    assert int(needle_mask.sum().item()) == 4
    for row in range(8):
        if bool(needle_mask[row]):
            assert int(y[row, -1].item()) == int(answers[row].item())
            assert int(answers[row].item()) in task.word_tokens
        else:
            assert int(answers[row].item()) == -1
    # Same generator seed reproduces the same batch.
    x2, y2, mask2, answers2 = _sample_training_batch(
        task, stream, batch_size=8, plain_fraction=0.5,
        generator=torch.Generator().manual_seed(123),
        device=torch.device("cpu"),
    )
    assert torch.equal(x, x2)
    assert torch.equal(y, y2)
    assert torch.equal(needle_mask, mask2)
    assert torch.equal(answers, answers2)


def test_evaluate_depth_curve_schema(tokenizer):
    task = build_needle_task(tokenizer, context_tokens=64, max_words=4)
    from tiny_llm.config import ModelConfig
    from tiny_llm.model import GPT

    cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=64,
        n_layer=1,
        n_head=2,
        n_embd=16,
        dropout=0.0,
        pos_encoding="rope",
    )
    torch.manual_seed(0)
    model = GPT(cfg).eval()
    haystacks = [[(i * 7 + j) % tokenizer.vocab_size for j in range(task.haystack_tokens)]
                 for i in range(4)]
    word_indices = [i % len(task.words) for i in range(4)]
    curve = evaluate_depth_curve(
        model, task, haystacks, word_indices, batch_size=4, device="cpu"
    )
    assert set(curve) == set(DEPTH_LABELS)
    for label in DEPTH_LABELS:
        row = curve[label]
        assert row["n"] == 4
        assert 0.0 <= row["accuracy"] <= 1.0
        assert 0.0 <= row["top5_accuracy"] <= 1.0
        assert 0.0 <= row["mean_answer_prob"] <= 1.0
        assert 0.0 <= row["mrr"] <= 1.0


def test_run_long_context_eval_tiny_cpu(tokenizer, tokenizer_path, tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_tokens(
        data_dir / "train.bin", count=4096, seed=2, vocab_size=tokenizer.vocab_size
    )
    _write_tokens(
        data_dir / "val.bin", count=2048, seed=3, vocab_size=tokenizer.vocab_size
    )
    results_path = tmp_path / "long_context.json"
    report = run_long_context_eval(
        data_dir=data_dir,
        tokenizer_path=tokenizer_path,
        results_path=results_path,
        steps=1,
        batch_size=2,
        context_tokens=48,
        eval_examples=4,
        max_words=4,
        n_layer=1,
        n_head=2,
        n_embd=16,
        block_size=64,
        val_batches=1,
        seed=1337,
        device="cpu",
        log_interval=1,
    )
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == report
    assert not report.get("blocked", False)
    assert report["verdict"]
    assert "summary" in report
    assert set(report["models"]) == {"rope", "learned"}
    assert report["models"]["rope"]["config"]["pos_encoding"] == "rope"
    assert report["models"]["learned"]["config"]["pos_encoding"] == "learned"
    assert report["models"]["rope"]["params"] < report["models"]["learned"]["params"]
    assert report["models"]["rope"]["non_embedding_params"] == report["models"][
        "learned"
    ]["non_embedding_params"]
    assert set(report["depth_curves"]) == {"rope", "learned"}
    for name in ("rope", "learned"):
        assert set(report["depth_curves"][name]) == set(DEPTH_LABELS)
        for label in DEPTH_LABELS:
            assert report["depth_curves"][name][label]["n"] == 4
    summary = report["summary"]
    assert "rope_mean_accuracy" in summary
    assert "learned_mean_accuracy" in summary
    assert "rope_middle_accuracy" in summary
    assert summary["chance_accuracy"] == pytest.approx(0.25)
    assert summary["context_tokens"] == 48
    assert summary["steps"] == 1
    assert "length_generalization" in report
    assert report["length_generalization"]["context_tokens"] == 64
    assert set(report["length_generalization"]["depth_curves"]) == {
        "rope",
        "learned",
    }
    assert summary["length_gen_context_tokens"] == 64
    assert "rope_length_gen_mean_accuracy" in summary
    assert "learned_length_gen_mean_accuracy" in summary


def test_main_cli_tiny_cpu(tokenizer, tokenizer_path, tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_tokens(
        data_dir / "train.bin", count=2048, seed=4, vocab_size=tokenizer.vocab_size
    )
    _write_tokens(
        data_dir / "val.bin", count=1024, seed=5, vocab_size=tokenizer.vocab_size
    )
    results_path = tmp_path / "cli.json"
    code = main(
        [
            "--data-dir", str(data_dir),
            "--tokenizer", str(tokenizer_path),
            "--results", str(results_path),
            "--steps", "1",
            "--batch-size", "2",
            "--context-tokens", "48",
            "--eval-examples", "2",
            "--max-words", "4",
            "--n-layer", "1",
            "--n-head", "2",
            "--n-embd", "16",
            "--block-size", "64",
            "--val-batches", "1",
            "--device", "cpu",
            "--log-interval", "1",
        ]
    )
    assert code == 0
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert not loaded.get("blocked", False)
    assert loaded["summary"]["eval_examples"] == 2


def test_run_long_context_eval_blocked_missing_data(tmp_path):
    results_path = tmp_path / "blocked.json"
    report = run_long_context_eval(
        data_dir=tmp_path / "missing",
        tokenizer_path=tmp_path / "missing" / "tokenizer.json",
        results_path=results_path,
        steps=1,
        eval_examples=2,
        device="cpu",
    )
    assert report["blocked"] is True
    assert "missing required data file" in report["blocker"]
    assert results_path.exists()
