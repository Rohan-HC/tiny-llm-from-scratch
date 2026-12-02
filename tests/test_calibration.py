from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from tiny_llm.calibration import (
    expected_calibration_error,
    next_token_calibration,
    task_calibration,
)
from tiny_llm.config import ModelConfig
from tiny_llm.model import GPT


class _StubTokenizer:
    """Minimal tokenizer exposing decode() and special_to_id."""

    def __init__(
        self, pieces: dict[int, str], eos_id: int | None = 3
    ) -> None:
        self.pieces = pieces
        self.special_to_id = (
            {"<|endoftext|>": eos_id} if eos_id is not None else {}
        )

    def decode(self, ids) -> str:
        return "".join(self.pieces.get(int(i), "") for i in ids)


class _DecodeOnlyTokenizer:
    def decode(self, ids) -> str:
        return "".join(str(int(i)) for i in ids)


class _ConstantLogitModel(nn.Module):
    """Returns the same logits at every position."""

    def __init__(self, logits: list[float], block_size: int = 8) -> None:
        super().__init__()
        self.register_buffer(
            "_logits", torch.tensor(logits, dtype=torch.float32)
        )
        self.cfg = ModelConfig(
            vocab_size=len(logits),
            block_size=block_size,
            n_layer=1,
            n_head=1,
            n_embd=8,
        )

    def forward(self, idx: torch.Tensor):
        batch, length = idx.shape
        logits = self._logits.to(idx.device).expand(batch, length, -1)
        return logits, None


class _PerfectNextTokenModel(nn.Module):
    """Predicts token (current + 1) % vocab at every position."""

    def __init__(self, vocab_size: int = 8, block_size: int = 8) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.cfg = ModelConfig(
            vocab_size=vocab_size,
            block_size=block_size,
            n_layer=1,
            n_head=1,
            n_embd=8,
        )

    def forward(self, idx: torch.Tensor):
        batch, length = idx.shape
        logits = torch.full(
            (batch, length, self.vocab_size), -10.0, device=idx.device
        )
        next_ids = (idx + 1) % self.vocab_size
        logits.scatter_(2, next_ids.unsqueeze(-1), 10.0)
        return logits, None


class _UniformModel(nn.Module):
    def __init__(self, vocab_size: int = 8, block_size: int = 8) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.cfg = ModelConfig(
            vocab_size=vocab_size,
            block_size=block_size,
            n_layer=1,
            n_head=1,
            n_embd=8,
        )

    def forward(self, idx: torch.Tensor):
        batch, length = idx.shape
        return (
            torch.zeros(
                (batch, length, self.vocab_size), device=idx.device
            ),
            None,
        )


def _tiny_gpt(
    vocab_size: int = 16, block_size: int = 8, seed: int = 0
) -> GPT:
    cfg = ModelConfig(
        vocab_size=vocab_size,
        block_size=block_size,
        n_layer=1,
        n_head=2,
        n_embd=8,
        dropout=0.0,
        tie_weights=True,
    )
    torch.manual_seed(seed)
    return GPT(cfg)


def _write_val_bin(path, tokens) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.asarray(tokens, dtype=np.uint16).tofile(path)


def _task_examples() -> list[dict]:
    return [
        {
            "prompt": "Q1",
            "answer": "Lily Lily",
            "prompt_ids": [0, 1],
            "target_ids": [2, 2],
            "input_ids": [0, 1, 2, 2],
            "labels": [-100, -100, 2, 2],
        },
        {
            "prompt": "Q2",
            "answer": "Tom",
            "prompt_ids": [0, 1],
            "target_ids": [2, 3],
            "input_ids": [0, 1, 2, 3],
            "labels": [-100, -100, 2, 3],
        },
        {
            "prompt": "Q3",
            "answer": "Lily Lily",
            "prompt_ids": [0, 1],
            "target_ids": [],
            "input_ids": [0, 1],
            "labels": [-100, -100],
        },
    ]


def _task_tokenizer() -> _StubTokenizer:
    return _StubTokenizer(
        {0: "x", 1: "y", 2: " Lily", 3: "<|endoftext|>"}, eos_id=3
    )


def test_ece_perfectly_calibrated_bin():
    result = expected_calibration_error(
        [0.5] * 10, [True] * 5 + [False] * 5, n_bins=10
    )
    assert result["ece"] == pytest.approx(0.0)
    assert result["mce"] == pytest.approx(0.0)
    assert result["n"] == 10
    assert result["n_bins"] == 10
    assert result["mean_confidence"] == pytest.approx(0.5)
    assert result["accuracy"] == pytest.approx(0.5)
    assert len(result["bins"]) == 10
    bin5 = result["bins"][5]
    assert bin5["lo"] == pytest.approx(0.5)
    assert bin5["hi"] == pytest.approx(0.6)
    assert bin5["count"] == 10
    assert bin5["accuracy"] == pytest.approx(0.5)
    assert bin5["confidence"] == pytest.approx(0.5)
    assert bin5["gap"] == pytest.approx(0.0)
    for i, bin_info in enumerate(result["bins"]):
        if i != 5:
            assert bin_info["count"] == 0
            assert bin_info["accuracy"] == 0.0
            assert bin_info["confidence"] == 0.0
            assert bin_info["gap"] == 0.0


def test_ece_perfectly_calibrated_multiple_bins():
    confidences = [0.25] * 20 + [0.75] * 20
    correct = [True] * 5 + [False] * 15 + [True] * 15 + [False] * 5
    result = expected_calibration_error(confidences, correct, n_bins=10)
    assert result["ece"] == pytest.approx(0.0)
    assert result["mce"] == pytest.approx(0.0)
    assert result["bins"][2]["count"] == 20
    assert result["bins"][2]["accuracy"] == pytest.approx(0.25)
    assert result["bins"][2]["confidence"] == pytest.approx(0.25)
    assert result["bins"][7]["count"] == 20
    assert result["bins"][7]["accuracy"] == pytest.approx(0.75)
    assert result["bins"][7]["confidence"] == pytest.approx(0.75)


def test_ece_all_confident_and_wrong():
    result = expected_calibration_error([0.9] * 4, [False] * 4, n_bins=10)
    assert result["ece"] == pytest.approx(0.9)
    assert result["mce"] == pytest.approx(0.9)
    assert result["mean_confidence"] == pytest.approx(0.9)
    assert result["accuracy"] == pytest.approx(0.0)
    last = result["bins"][-1]
    assert last["lo"] == pytest.approx(0.9)
    assert last["hi"] == pytest.approx(1.0)
    assert last["count"] == 4
    assert last["accuracy"] == pytest.approx(0.0)
    assert last["confidence"] == pytest.approx(0.9)
    assert last["gap"] == pytest.approx(0.9)


def test_ece_boundary_one_lands_in_last_bin():
    result = expected_calibration_error([1.0, 1.0], [True, False], n_bins=10)
    assert result["bins"][-1]["count"] == 2
    assert result["bins"][-1]["accuracy"] == pytest.approx(0.5)
    assert result["bins"][-1]["confidence"] == pytest.approx(1.0)
    assert result["bins"][-1]["gap"] == pytest.approx(0.5)
    assert result["ece"] == pytest.approx(0.5)
    assert result["mce"] == pytest.approx(0.5)
    assert sum(b["count"] for b in result["bins"]) == 2


def test_ece_zero_and_exact_bin_edges():
    result = expected_calibration_error(
        [0.0, 0.3, 0.3], [False, True, False], n_bins=10
    )
    assert result["bins"][0]["count"] == 1
    assert result["bins"][0]["lo"] == 0.0
    assert result["bins"][0]["hi"] == pytest.approx(0.1)
    assert result["bins"][3]["count"] == 2
    assert result["bins"][3]["lo"] == pytest.approx(0.3)
    assert result["bins"][3]["hi"] == pytest.approx(0.4)
    assert result["bins"][2]["count"] == 0


def test_ece_empty_bins_and_mce():
    result = expected_calibration_error(
        [0.05, 0.05, 0.95], [True, False, True], n_bins=10
    )
    assert result["bins"][0]["count"] == 2
    assert result["bins"][0]["accuracy"] == pytest.approx(0.5)
    assert result["bins"][0]["confidence"] == pytest.approx(0.05)
    assert result["bins"][0]["gap"] == pytest.approx(0.45)
    assert result["bins"][9]["count"] == 1
    assert result["bins"][9]["accuracy"] == pytest.approx(1.0)
    assert result["bins"][9]["confidence"] == pytest.approx(0.95)
    assert result["bins"][9]["gap"] == pytest.approx(0.05)
    for i in range(1, 9):
        assert result["bins"][i]["count"] == 0
        assert result["bins"][i]["accuracy"] == 0.0
        assert result["bins"][i]["confidence"] == 0.0
        assert result["bins"][i]["gap"] == 0.0
    expected_ece = (2 / 3) * 0.45 + (1 / 3) * 0.05
    assert result["ece"] == pytest.approx(expected_ece)
    assert result["mce"] == pytest.approx(0.45)
    assert result["mean_confidence"] == pytest.approx(
        (0.05 + 0.05 + 0.95) / 3
    )
    assert result["accuracy"] == pytest.approx(2 / 3)


def test_ece_single_bin():
    result = expected_calibration_error([0.2, 0.8], [True, False], n_bins=1)
    assert len(result["bins"]) == 1
    assert result["bins"][0]["lo"] == 0.0
    assert result["bins"][0]["hi"] == 1.0
    assert result["bins"][0]["count"] == 2
    assert result["bins"][0]["accuracy"] == pytest.approx(0.5)
    assert result["bins"][0]["confidence"] == pytest.approx(0.5)
    assert result["ece"] == pytest.approx(0.0)
    assert result["mce"] == pytest.approx(0.0)


def test_ece_accepts_bool_int_and_array_inputs():
    results = [
        expected_calibration_error([0.5, 0.5], [True, False]),
        expected_calibration_error([0.5, 0.5], [1, 0]),
        expected_calibration_error(
            np.array([0.5, 0.5]), np.array([1, 0])
        ),
        expected_calibration_error(
            torch.tensor([0.5, 0.5]), torch.tensor([True, False])
        ),
    ]
    for result in results:
        assert result["ece"] == pytest.approx(0.0)
        assert result["accuracy"] == pytest.approx(0.5)
        assert result["n"] == 2


@pytest.mark.parametrize(
    ("confidences", "correct", "n_bins"),
    [
        ([0.5], [True, False], 10),
        ([0.5, 0.5], [True], 10),
        ([], [], 10),
        ([-0.01], [True], 10),
        ([1.01], [True], 10),
        ([float("nan")], [True], 10),
        ([float("inf")], [True], 10),
        ([0.5], [True], 0),
        ([0.5], [True], -2),
        ([0.5], [True], 2.5),
        ([0.5], [True], True),
        ([0.5], [2], 10),
        ([0.5], [0.5], 10),
        (["0.5"], [True], 10),
        ([None], [True], 10),
    ],
)
def test_ece_invalid_inputs_raise(confidences, correct, n_bins):
    with pytest.raises(ValueError):
        expected_calibration_error(confidences, correct, n_bins=n_bins)


def test_ece_non_sequence_input_raises():
    with pytest.raises(ValueError):
        expected_calibration_error(0.5, [True])


def test_next_token_calibration_keys_and_metrics(tmp_path):
    vocab_size = 16
    tokens = np.random.default_rng(0).integers(
        0, vocab_size, size=256
    ).astype(np.uint16)
    _write_val_bin(tmp_path / "val.bin", tokens)
    model = _tiny_gpt(vocab_size=vocab_size, block_size=8, seed=0)

    result = next_token_calibration(
        model,
        tmp_path,
        "cpu",
        block_size=8,
        batch_size=4,
        max_batches=3,
        max_tokens=1000,
        seed=123,
        n_bins=5,
    )
    assert set(result) == {
        "ece",
        "mce",
        "n_tokens",
        "n_batches",
        "mean_confidence",
        "top1_accuracy",
        "nll",
        "n_bins",
        "bins",
        "batch_size",
        "block_size",
    }
    assert result["n_batches"] == 3
    assert result["n_tokens"] == 3 * 4 * 8
    assert result["batch_size"] == 4
    assert result["block_size"] == 8
    assert result["n_bins"] == 5
    assert len(result["bins"]) == 5
    assert 0.0 <= result["ece"] <= 1.0
    assert 0.0 <= result["mce"] <= 1.0
    assert 0.0 <= result["mean_confidence"] <= 1.0
    assert 0.0 <= result["top1_accuracy"] <= 1.0
    assert math.isfinite(result["nll"])
    assert result["nll"] > 0.0
    assert sum(b["count"] for b in result["bins"]) == result["n_tokens"]
    recomputed_ece = sum(
        (b["count"] / result["n_tokens"]) * b["gap"]
        for b in result["bins"]
        if b["count"] > 0
    )
    assert result["ece"] == pytest.approx(recomputed_ece)
    non_empty_gaps = [b["gap"] for b in result["bins"] if b["count"] > 0]
    assert result["mce"] == pytest.approx(max(non_empty_gaps))
    weighted_acc = (
        sum(b["count"] * b["accuracy"] for b in result["bins"])
        / result["n_tokens"]
    )
    assert result["top1_accuracy"] == pytest.approx(weighted_acc)
    weighted_conf = (
        sum(b["count"] * b["confidence"] for b in result["bins"])
        / result["n_tokens"]
    )
    assert result["mean_confidence"] == pytest.approx(weighted_conf)


def test_next_token_calibration_deterministic(tmp_path):
    tokens = np.random.default_rng(1).integers(
        0, 16, size=256
    ).astype(np.uint16)
    _write_val_bin(tmp_path / "val.bin", tokens)
    model = _tiny_gpt(vocab_size=16, block_size=8, seed=1)
    kwargs = {
        "block_size": 8,
        "batch_size": 4,
        "max_batches": 4,
        "max_tokens": 1000,
        "seed": 42,
        "n_bins": 5,
    }
    first = next_token_calibration(model, tmp_path, "cpu", **kwargs)
    second = next_token_calibration(model, tmp_path, "cpu", **kwargs)
    assert first == second


def test_next_token_calibration_max_tokens_cap(tmp_path):
    tokens = np.random.default_rng(2).integers(
        0, 16, size=256
    ).astype(np.uint16)
    _write_val_bin(tmp_path / "val.bin", tokens)
    model = _tiny_gpt(vocab_size=16, block_size=8, seed=2)
    capped = next_token_calibration(
        model,
        tmp_path,
        "cpu",
        block_size=8,
        batch_size=4,
        max_batches=5,
        max_tokens=50,
        seed=7,
        n_bins=5,
    )
    assert capped["n_tokens"] == 50
    assert capped["n_batches"] == 2
    exact = next_token_calibration(
        model,
        tmp_path,
        "cpu",
        block_size=8,
        batch_size=4,
        max_batches=2,
        max_tokens=50,
        seed=7,
        n_bins=5,
    )
    assert capped == exact
    exact_batch = next_token_calibration(
        model,
        tmp_path,
        "cpu",
        block_size=8,
        batch_size=4,
        max_batches=5,
        max_tokens=32,
        seed=7,
        n_bins=5,
    )
    assert exact_batch["n_tokens"] == 32
    assert exact_batch["n_batches"] == 1


def test_next_token_calibration_default_block_size_from_model(tmp_path):
    tokens = np.random.default_rng(3).integers(
        0, 16, size=256
    ).astype(np.uint16)
    _write_val_bin(tmp_path / "val.bin", tokens)
    model = _tiny_gpt(vocab_size=16, block_size=8, seed=3)
    result = next_token_calibration(
        model,
        tmp_path,
        "cpu",
        batch_size=2,
        max_batches=1,
        max_tokens=100,
        seed=0,
        n_bins=4,
    )
    assert result["block_size"] == 8
    assert result["n_tokens"] == 2 * 8


def test_next_token_calibration_perfect_model(tmp_path):
    vocab_size = 8
    tokens = np.arange(256, dtype=np.uint16) % vocab_size
    _write_val_bin(tmp_path / "val.bin", tokens)
    model = _PerfectNextTokenModel(vocab_size=vocab_size, block_size=8)
    result = next_token_calibration(
        model,
        tmp_path,
        "cpu",
        block_size=8,
        batch_size=4,
        max_batches=3,
        max_tokens=1000,
        seed=0,
        n_bins=10,
    )
    assert result["top1_accuracy"] == pytest.approx(1.0)
    assert result["mean_confidence"] == pytest.approx(1.0, abs=1e-6)
    assert result["nll"] == pytest.approx(0.0, abs=1e-6)
    assert result["ece"] == pytest.approx(0.0, abs=1e-6)
    assert result["mce"] == pytest.approx(0.0, abs=1e-6)


def test_next_token_calibration_uniform_model(tmp_path):
    vocab_size = 8
    tokens = np.random.default_rng(4).integers(
        0, vocab_size, size=256
    ).astype(np.uint16)
    _write_val_bin(tmp_path / "val.bin", tokens)
    model = _UniformModel(vocab_size=vocab_size, block_size=8)
    result = next_token_calibration(
        model,
        tmp_path,
        "cpu",
        block_size=8,
        batch_size=4,
        max_batches=2,
        max_tokens=1000,
        seed=0,
        n_bins=10,
    )
    assert result["mean_confidence"] == pytest.approx(1.0 / vocab_size)
    assert result["nll"] == pytest.approx(math.log(vocab_size))
    assert 0.0 <= result["ece"] <= 1.0


def test_next_token_calibration_missing_val_bin(tmp_path):
    model = _tiny_gpt()
    with pytest.raises(FileNotFoundError):
        next_token_calibration(model, tmp_path, "cpu", block_size=8)
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        next_token_calibration(model, empty_dir, "cpu", block_size=8)


def test_next_token_calibration_invalid_args(tmp_path):
    tokens = np.zeros(64, dtype=np.uint16)
    _write_val_bin(tmp_path / "val.bin", tokens)
    model = _tiny_gpt()
    with pytest.raises(ValueError):
        next_token_calibration(
            model, tmp_path, "cpu", block_size=8, batch_size=0
        )
    with pytest.raises(ValueError):
        next_token_calibration(
            model, tmp_path, "cpu", block_size=8, max_batches=0
        )
    with pytest.raises(ValueError):
        next_token_calibration(
            model, tmp_path, "cpu", block_size=8, max_tokens=0
        )
    with pytest.raises(ValueError):
        next_token_calibration(
            model, tmp_path, "cpu", block_size=8, n_bins=0
        )
    with pytest.raises(ValueError):
        next_token_calibration(model, tmp_path, "cpu", block_size=0)
    with pytest.raises(ValueError):
        next_token_calibration(
            model, tmp_path, "cpu", block_size=8, seed=1.5
        )
    with pytest.raises(ValueError):
        next_token_calibration(object(), tmp_path, "cpu", block_size=None)
    with pytest.raises(ValueError):
        next_token_calibration(model, tmp_path, "cpu", block_size=1000)


def test_task_calibration_records_and_metrics():
    model = _ConstantLogitModel([0.0, 0.0, 2.0, 0.0], block_size=8)
    tokenizer = _task_tokenizer()
    examples = _task_examples()
    result = task_calibration(
        model,
        tokenizer,
        examples,
        "cpu",
        block_size=8,
        max_new_tokens=2,
        batch_size=2,
        n_bins=4,
    )
    assert set(result) == {
        "ece",
        "mce",
        "n",
        "n_bins",
        "mean_confidence",
        "accuracy",
        "bins",
        "records",
    }
    assert result["n"] == 3
    assert result["n_bins"] == 4
    assert len(result["bins"]) == 4
    assert len(result["records"]) == 3

    denom = 3.0 + math.exp(2.0)
    p2 = math.exp(2.0) / denom
    p3 = 1.0 / denom
    expected_confidences = [p2, math.sqrt(p2 * p3), 0.0]
    expected_correct = [True, False, True]

    for record, example, confidence, correct in zip(
        result["records"], examples, expected_confidences, expected_correct
    ):
        assert set(record) == {
            "prompt",
            "answer",
            "prediction",
            "correct",
            "confidence",
        }
        assert record["prompt"] == example["prompt"]
        assert record["answer"] == example["answer"]
        assert record["prediction"] == "Lily Lily"
        assert record["correct"] is correct
        assert record["confidence"] == pytest.approx(confidence)
        assert 0.0 <= record["confidence"] <= 1.0

    assert result["accuracy"] == pytest.approx(2 / 3)
    assert result["mean_confidence"] == pytest.approx(
        sum(expected_confidences) / 3
    )
    expected = expected_calibration_error(
        expected_confidences, expected_correct, n_bins=4
    )
    assert result["ece"] == pytest.approx(expected["ece"])
    assert result["mce"] == pytest.approx(expected["mce"])
    assert len(result["bins"]) == len(expected["bins"])
    for actual_bin, expected_bin in zip(result["bins"], expected["bins"]):
        assert actual_bin["count"] == expected_bin["count"]
        assert actual_bin["lo"] == pytest.approx(expected_bin["lo"])
        assert actual_bin["hi"] == pytest.approx(expected_bin["hi"])
        assert actual_bin["accuracy"] == pytest.approx(
            expected_bin["accuracy"]
        )
        assert actual_bin["confidence"] == pytest.approx(
            expected_bin["confidence"]
        )
        assert actual_bin["gap"] == pytest.approx(expected_bin["gap"])
    assert 0.0 <= result["ece"] <= 1.0
    assert 0.0 <= result["mce"] <= 1.0


def test_task_calibration_batching_matches_single():
    model = _ConstantLogitModel([0.0, 0.0, 2.0, 0.0], block_size=8)
    tokenizer = _task_tokenizer()
    examples = _task_examples()
    batched = task_calibration(
        model,
        tokenizer,
        examples,
        "cpu",
        block_size=8,
        max_new_tokens=2,
        batch_size=3,
        n_bins=4,
    )
    single = task_calibration(
        model,
        tokenizer,
        examples,
        "cpu",
        block_size=8,
        max_new_tokens=2,
        batch_size=1,
        n_bins=4,
    )
    assert batched == single


def test_task_calibration_with_tiny_gpt():
    model = _tiny_gpt(vocab_size=16, block_size=16, seed=5)
    tokenizer = _StubTokenizer(
        {i: chr(ord("a") + i) for i in range(16)}, eos_id=15
    )
    examples = []
    for i in range(5):
        prompt_ids = [i % 16, (i + 1) % 16, (i + 2) % 16]
        target_ids = [(i + 3) % 16, (i + 4) % 16]
        input_ids = prompt_ids + target_ids
        labels = [-100] * len(prompt_ids) + target_ids
        examples.append(
            {
                "prompt": f"prompt {i}",
                "answer": tokenizer.decode(target_ids),
                "prompt_ids": prompt_ids,
                "target_ids": target_ids,
                "input_ids": input_ids,
                "labels": labels,
            }
        )
    result = task_calibration(
        model,
        tokenizer,
        examples,
        "cpu",
        block_size=16,
        max_new_tokens=3,
        batch_size=2,
        n_bins=5,
    )
    assert result["n"] == len(examples)
    assert result["n_bins"] == 5
    assert len(result["records"]) == len(examples)
    assert len(result["bins"]) == 5
    assert sum(b["count"] for b in result["bins"]) == len(examples)
    for record in result["records"]:
        assert set(record) == {
            "prompt",
            "answer",
            "prediction",
            "correct",
            "confidence",
        }
        assert 0.0 <= record["confidence"] <= 1.0
        assert record["correct"] == (
            record["prediction"].lower() == record["answer"].lower()
        )
    expected_accuracy = sum(
        1 for record in result["records"] if record["correct"]
    ) / len(examples)
    assert result["accuracy"] == pytest.approx(expected_accuracy)
    assert 0.0 <= result["ece"] <= 1.0
    assert 0.0 <= result["mce"] <= 1.0


def test_task_calibration_no_target_tokens_and_first_label_ignored():
    model = _ConstantLogitModel([0.0, 0.0, 2.0, 0.0], block_size=8)
    tokenizer = _task_tokenizer()
    examples = [
        {
            "prompt": "Q",
            "answer": "Lily Lily",
            "prompt_ids": [0, 1],
            "target_ids": [],
            "input_ids": [0, 1],
            "labels": [-100, -100],
        },
        {
            "prompt": "Q",
            "answer": "Lily Lily",
            "prompt_ids": [0, 1],
            "target_ids": [2],
            "input_ids": [0, 1, 2],
            "labels": [2, -100, 2],
        },
    ]
    result = task_calibration(
        model,
        tokenizer,
        examples,
        "cpu",
        block_size=8,
        max_new_tokens=2,
        batch_size=2,
        n_bins=4,
    )
    denom = 3.0 + math.exp(2.0)
    p2 = math.exp(2.0) / denom
    assert result["records"][0]["confidence"] == 0.0
    assert result["records"][1]["confidence"] == pytest.approx(p2)


def test_task_calibration_zero_new_tokens():
    model = _ConstantLogitModel([0.0, 0.0, 2.0, 0.0], block_size=8)
    tokenizer = _task_tokenizer()
    examples = _task_examples()[:1]
    result = task_calibration(
        model,
        tokenizer,
        examples,
        "cpu",
        block_size=8,
        max_new_tokens=0,
        batch_size=1,
        n_bins=4,
    )
    assert result["records"][0]["prediction"] == ""
    assert result["records"][0]["correct"] is False
    assert result["records"][0]["confidence"] > 0.0


def test_task_calibration_case_insensitive_match():
    model = _ConstantLogitModel([0.0, 0.0, 2.0, 0.0], block_size=8)
    tokenizer = _task_tokenizer()
    examples = [
        {
            "prompt": "Q",
            "answer": "lily lily",
            "prompt_ids": [0, 1],
            "target_ids": [2, 2],
            "input_ids": [0, 1, 2, 2],
            "labels": [-100, -100, 2, 2],
        }
    ]
    result = task_calibration(
        model,
        tokenizer,
        examples,
        "cpu",
        block_size=8,
        max_new_tokens=2,
        batch_size=1,
        n_bins=4,
    )
    assert result["records"][0]["prediction"] == "Lily Lily"
    assert result["records"][0]["correct"] is True
    assert result["accuracy"] == 1.0


def test_task_calibration_decode_only_tokenizer():
    model = _ConstantLogitModel([0.0, 0.0, 2.0, 0.0], block_size=8)
    tokenizer = _DecodeOnlyTokenizer()
    examples = _task_examples()[:1]
    result = task_calibration(
        model,
        tokenizer,
        examples,
        "cpu",
        block_size=8,
        max_new_tokens=2,
        batch_size=1,
        n_bins=4,
    )
    assert result["records"][0]["prediction"] == "22"
    assert result["records"][0]["correct"] is False
    assert 0.0 <= result["records"][0]["confidence"] <= 1.0


def test_task_calibration_empty_examples_raises():
    model = _ConstantLogitModel([0.0, 0.0, 2.0, 0.0], block_size=8)
    tokenizer = _task_tokenizer()
    with pytest.raises(ValueError):
        task_calibration(model, tokenizer, [], "cpu")


def test_task_calibration_invalid_args():
    model = _ConstantLogitModel([0.0, 0.0, 2.0, 0.0], block_size=8)
    tokenizer = _task_tokenizer()
    examples = _task_examples()
    with pytest.raises(ValueError):
        task_calibration(
            model, tokenizer, examples, "cpu", block_size=0
        )
    with pytest.raises(ValueError):
        task_calibration(
            model, tokenizer, examples, "cpu", batch_size=0
        )
    with pytest.raises(ValueError):
        task_calibration(model, tokenizer, examples, "cpu", n_bins=0)
    with pytest.raises(ValueError):
        task_calibration(
            model, tokenizer, examples, "cpu", max_new_tokens=-1
        )
