"""Tests for the Phase 10 multi-hop long-context v2 evaluation."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from tiny_llm.config import ModelConfig
from tiny_llm.long_context_v2 import (
    CHEST_TYPES,
    DEPTH_LABELS,
    DEPTHS,
    DOOR_COLORS,
    KEY_NAMES,
    ROOM_NAMES,
    _sample_training_batch,
    build_multihop_task,
    evaluate_depth_curves,
    main,
    pattern_retrieve,
    run_long_context_v2_eval,
)
from tiny_llm.model import GPT
from tiny_llm.tokenizer import BPETokenizer


def _tokenizer_text() -> str:
    parts: list[str] = []
    for door in DOOR_COLORS:
        for key in KEY_NAMES:
            for chest in CHEST_TYPES:
                parts.append(f"The {door} door uses the {key} key.")
                parts.append(f"The {key} key opens the {chest}.")
                for room in ROOM_NAMES:
                    parts.append(f"The {chest} is in the {room}.")
                parts.append(f"The key for the {door} door opens the")
                parts.append(
                    f"The key for the {door} door opens the chest in the"
                )
    return " ".join(parts)


@pytest.fixture(scope="module")
def tokenizer_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("tokenizer") / "tokenizer.json"
    tokenizer = BPETokenizer.train(_tokenizer_text(), vocab_size=360)
    tokenizer.save(path)
    return path


@pytest.fixture(scope="module")
def tokenizer(tokenizer_path):
    return BPETokenizer.load(tokenizer_path)


def _write_tokens(
    path: Path, count: int = 4096, seed: int = 0, vocab_size: int = 360
) -> None:
    rng = np.random.default_rng(seed)
    tokens = rng.integers(0, vocab_size, size=count, dtype=np.uint16)
    tokens.tofile(path)


def test_build_multihop_task_and_context(tokenizer):
    task2 = build_multihop_task(tokenizer, context_tokens=128, hops=2)
    task3 = build_multihop_task(tokenizer, context_tokens=128, hops=3)
    assert len(task2.chest_types) >= 4
    assert len(task2.room_names) >= 4
    assert task2.query_template == "The key for the {door} door opens the"
    assert (
        task3.query_template
        == "The key for the {door} door opens the chest in the"
    )

    example2 = task2.build_example(random.Random(1))
    assert example2.hops == 2
    assert example2.room is None
    assert len(example2.needle_texts) == 2
    assert example2.answer_word == example2.chest
    assert example2.answer_token not in example2.query_tokens
    haystack_len = task2.haystack_tokens(example2)
    assert haystack_len >= 16
    haystack = list(range(100, 100 + haystack_len))
    for depth in DEPTHS:
        context = task2.build_context(haystack, example2, depth)
        assert len(context) == 128
        assert context[-len(example2.query_tokens) :] == example2.query_tokens
        position = int(round(depth * haystack_len))
        assert (
            context[position : position + len(example2.needle_tokens)]
            == example2.needle_tokens
        )
    with pytest.raises(ValueError):
        task2.build_context(haystack, example2, 1.5)
    with pytest.raises(ValueError):
        task2.build_context(haystack[:-1], example2, 0.5)

    example3 = task3.build_example(random.Random(2))
    assert example3.hops == 3
    assert example3.room is not None
    assert len(example3.needle_texts) == 3
    assert example3.answer_word == example3.room
    assert example3.answer_token not in example3.query_tokens
    haystack3 = list(range(200, 200 + task3.haystack_tokens(example3)))
    context3 = task3.build_context(haystack3, example3, 0.5)
    assert len(context3) == 128
    assert context3[-len(example3.query_tokens) :] == example3.query_tokens

    with pytest.raises(ValueError):
        build_multihop_task(tokenizer, context_tokens=128, hops=4)
    with pytest.raises(ValueError):
        build_multihop_task(tokenizer, context_tokens=32, hops=2)


def test_pattern_retrieve_2hop_and_3hop(tokenizer):
    for hops in (2, 3):
        task = build_multihop_task(tokenizer, context_tokens=128, hops=hops)
        example = task.build_example(random.Random(10 + hops))
        haystack = [
            (300 + index) % tokenizer.vocab_size
            for index in range(task.haystack_tokens(example))
        ]
        context = task.build_context(haystack, example, 0.5)
        retrieved = pattern_retrieve(context, tokenizer, hops)
        assert retrieved["ok"] is True
        assert retrieved["answer_token"] == example.answer_token
        assert retrieved["answer_word"] == example.answer_word
        assert retrieved["door"] == example.door
        assert retrieved["key"] == example.key
        assert retrieved["chest"] == example.chest
        if hops == 3:
            assert retrieved["room"] == example.room
        else:
            assert retrieved["room"] is None

    missing = pattern_retrieve([1, 2, 3], tokenizer, 2)
    assert missing["ok"] is False


def test_sample_training_batch_shapes_and_determinism(tokenizer, tmp_path):
    tasks_by_hops = {
        2: build_multihop_task(tokenizer, context_tokens=64, hops=2),
        3: build_multihop_task(tokenizer, context_tokens=64, hops=3),
    }
    path = tmp_path / "train.bin"
    _write_tokens(path, count=4096, seed=1, vocab_size=tokenizer.vocab_size)
    from tiny_llm.long_context_v2 import _TokenStream

    stream = _TokenStream(path)
    x, y, answers, hop_labels = _sample_training_batch(
        tasks_by_hops,
        stream,
        batch_size=4,
        context_tokens=64,
        rng=random.Random(123),
        generator=torch.Generator().manual_seed(123),
        hop_prob=0.5,
        device=torch.device("cpu"),
    )
    assert x.shape == (4, 64)
    assert y.shape == (4, 64)
    assert answers.shape == (4,)
    assert hop_labels.shape == (4,)
    assert torch.equal(y[:, -1], answers)
    assert set(hop_labels.tolist()) <= {2, 3}
    x2, y2, answers2, hop_labels2 = _sample_training_batch(
        tasks_by_hops,
        stream,
        batch_size=4,
        context_tokens=64,
        rng=random.Random(123),
        generator=torch.Generator().manual_seed(123),
        hop_prob=0.5,
        device=torch.device("cpu"),
    )
    assert torch.equal(x, x2)
    assert torch.equal(y, y2)
    assert torch.equal(answers, answers2)
    assert torch.equal(hop_labels, hop_labels2)


def test_evaluate_depth_curves_schema(tokenizer):
    task = build_multihop_task(tokenizer, context_tokens=64, hops=2)
    examples = [task.build_example(random.Random(i)) for i in range(3)]
    haystacks = [
        [
            (i * 7 + j) % tokenizer.vocab_size
            for j in range(task.haystack_tokens(example))
        ]
        for i, example in enumerate(examples)
    ]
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
    curve = evaluate_depth_curves(
        model, task, examples, haystacks, batch_size=3, device="cpu"
    )
    assert set(curve) == set(DEPTH_LABELS)
    for label in DEPTH_LABELS:
        row = curve[label]
        assert row["n"] == 3
        assert 0.0 <= row["accuracy"] <= 1.0
        assert 0.0 <= row["top5_accuracy"] <= 1.0
        assert 0.0 <= row["mean_answer_prob"] <= 1.0
        assert 0.0 <= row["mrr"] <= 1.0


def test_run_long_context_v2_eval_tiny_cpu(
    tokenizer, tokenizer_path, tmp_path
):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_tokens(
        data_dir / "train.bin",
        count=4096,
        seed=2,
        vocab_size=tokenizer.vocab_size,
    )
    _write_tokens(
        data_dir / "val.bin",
        count=2048,
        seed=3,
        vocab_size=tokenizer.vocab_size,
    )
    results_path = tmp_path / "long_context_v2.json"
    report = run_long_context_v2_eval(
        data_dir=data_dir,
        tokenizer_path=tokenizer_path,
        results_path=results_path,
        steps=1,
        batch_size=2,
        eval_examples=2,
        context_lengths=(64, 96),
        litm_lengths=(64, 96),
        n_layer=1,
        n_head=2,
        n_embd=16,
        block_size=96,
        seed=1337,
        device="cpu",
        log_interval=1,
    )
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == report
    assert not report.get("blocked", False)
    assert report["verdict"]
    summary = report["summary"]
    assert summary["steps"] == 1
    assert summary["eval_examples"] == 2
    assert summary["context_lengths"] == [64, 96]
    assert summary["litm_lengths"] == [64, 96]
    assert summary["chance_accuracy"] == pytest.approx(1 / 6)
    assert summary["pattern_2hop_mean_accuracy"] >= 0.9
    assert summary["pattern_3hop_mean_accuracy"] >= 0.9
    assert "context_rot_first_accuracy" in summary
    assert "context_rot_last_accuracy" in summary
    assert "context_rot_drop" in summary
    assert "lost_in_middle_64_middle_minus_edges" in summary
    assert "lost_in_middle_96_middle_minus_edges" in summary
    assert set(report["context_rot"]["by_length"]) == {"64", "96"}
    assert set(report["lost_in_the_middle"]["by_length"]) == {"64", "96"}
    for length_key in ("64", "96"):
        for hops_key in ("2hop", "3hop"):
            curve = report["context_rot"]["by_length"][length_key][hops_key][
                "depth_curves"
            ]
            assert set(curve) == set(DEPTH_LABELS)
            for label in DEPTH_LABELS:
                assert curve[label]["n"] == 2
        litm = report["lost_in_the_middle"]["by_length"][length_key]
        assert set(litm) == {"2hop", "3hop", "overall"}
        assert "middle_minus_edges" in litm["overall"]["summary"]
    assert report["model"]["config"]["pos_encoding"] == "rope"
    assert report["model"]["params"] > 0
    assert report["training"]["steps"] == 1
    assert report["caveats"]


def test_main_cli_tiny(tokenizer, tokenizer_path, tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_tokens(
        data_dir / "train.bin",
        count=2048,
        seed=4,
        vocab_size=tokenizer.vocab_size,
    )
    _write_tokens(
        data_dir / "val.bin",
        count=1024,
        seed=5,
        vocab_size=tokenizer.vocab_size,
    )
    results_path = tmp_path / "cli.json"
    code = main(
        [
            "--data-dir", str(data_dir),
            "--tokenizer", str(tokenizer_path),
            "--results", str(results_path),
            "--steps", "1",
            "--batch-size", "2",
            "--eval-examples", "2",
            "--context-lengths", "64,96",
            "--litm-lengths", "64,96",
            "--n-layer", "1",
            "--n-head", "2",
            "--n-embd", "16",
            "--block-size", "96",
            "--device", "cpu",
            "--log-interval", "1",
        ]
    )
    assert code == 0
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert not loaded.get("blocked", False)
    assert loaded["summary"]["context_lengths"] == [64, 96]


def test_run_long_context_v2_eval_blocked_missing_data(tmp_path):
    results_path = tmp_path / "blocked.json"
    report = run_long_context_v2_eval(
        data_dir=tmp_path / "missing",
        tokenizer_path=tmp_path / "missing" / "tokenizer.json",
        results_path=results_path,
        steps=1,
        eval_examples=2,
        context_lengths=(64, 96),
        litm_lengths=(64, 96),
        block_size=96,
        device="cpu",
    )
    assert report["blocked"] is True
    assert "missing required data file" in report["blocker"]
    assert results_path.exists()
