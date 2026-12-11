from __future__ import annotations

import math

import pytest
import torch

from tiny_llm.circuits import build_copy_task, evaluate_copying
from tiny_llm.config import ModelConfig
from tiny_llm.model import GPT
from tiny_llm.patching import (
    capture_residuals,
    run_patching_experiment,
    run_with_residual_patch,
)

DEVICE = torch.device("cpu")


@pytest.fixture
def cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=32,
        block_size=32,
        n_layer=2,
        n_head=2,
        n_embd=16,
        dropout=0.0,
        tie_weights=True,
    )


@pytest.fixture
def model(cfg: ModelConfig) -> GPT:
    torch.manual_seed(0)
    return GPT(cfg).eval()


def _make_task(
    vocab_size: int = 32,
    max_len: int = 6,
    lengths: tuple[int, ...] = (3, 4, 5, 6, 2),
    seed: int = 1,
) -> dict:
    generator = torch.Generator().manual_seed(seed)
    n_sentences = len(lengths)
    clean = torch.zeros((n_sentences, 2 * max_len), dtype=torch.long)
    corrupt = torch.zeros((n_sentences, 2 * max_len), dtype=torch.long)
    for i, length in enumerate(lengths):
        sentence = torch.randint(
            1, vocab_size, (length,), generator=generator, dtype=torch.long
        )
        other = torch.randint(
            1, vocab_size, (length,), generator=generator, dtype=torch.long
        )
        while torch.equal(sentence, other):
            other = torch.randint(
                1, vocab_size, (length,), generator=generator, dtype=torch.long
            )
        clean[i, :length] = sentence
        clean[i, length : 2 * length] = sentence
        corrupt[i, :length] = other
        corrupt[i, length : 2 * length] = sentence
    return {
        "clean": clean,
        "corrupt": corrupt,
        "lengths": list(lengths),
        "max_len": max_len,
        "n_sentences": n_sentences,
    }


@pytest.fixture
def task() -> dict:
    return _make_task()


def _second_copy_accuracy(logits, targets, lengths) -> float:
    predictions = logits.argmax(dim=-1)
    per_sentence = []
    for i, length in enumerate(lengths):
        predicted = predictions[i, length - 1 : 2 * length - 1]
        target = targets[i, length : 2 * length]
        per_sentence.append(float((predicted == target).float().mean().item()))
    return sum(per_sentence) / len(per_sentence)


def _assert_nested_close(left, right, tol: float = 1e-7) -> None:
    if isinstance(left, dict):
        assert set(left) == set(right)
        for key in left:
            _assert_nested_close(left[key], right[key], tol)
    elif isinstance(left, list):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            _assert_nested_close(a, b, tol)
    elif isinstance(left, float):
        assert left == pytest.approx(right, abs=tol)
    else:
        assert left == right


def _assert_no_hooks(model: GPT) -> None:
    for block in model.blocks:
        assert len(block._forward_hooks) == 0


def test_capture_residuals_shapes_and_values(model, task):
    clean = task["clean"]
    batch_size, full_len = clean.shape
    input_len = full_len - 1
    layers = [0, 1]
    residuals = capture_residuals(model, clean, layers, DEVICE)
    assert list(residuals) == layers
    for layer in layers:
        residual = residuals[layer]
        assert residual.shape == (batch_size, input_len, model.cfg.n_embd)
        assert residual.dtype == torch.float32
        assert not residual.requires_grad
    _assert_no_hooks(model)
    with torch.no_grad():
        x = model.token_embedding(clean[:, :-1]) + model.position_embedding(
            torch.arange(input_len, device=DEVICE)
        )
        x = model.dropout(x)
        for layer, block in enumerate(model.blocks):
            x = block(x)
            assert torch.allclose(residuals[layer], x, atol=1e-6)
    logits, _ = model(clean[:, :-1])
    assert logits.shape == (batch_size, input_len, model.cfg.vocab_size)


def test_capture_residuals_subset_order_and_duplicates(model, task):
    clean = task["clean"]
    single = capture_residuals(model, clean, [1], DEVICE)
    assert list(single) == [1]
    reversed_layers = capture_residuals(model, clean, [1, 0], DEVICE)
    assert list(reversed_layers) == [1, 0]
    both = capture_residuals(model, clean, [0, 1], DEVICE)
    assert torch.allclose(reversed_layers[0], both[0])
    assert torch.allclose(reversed_layers[1], both[1])
    duplicates = capture_residuals(model, clean, [0, 0, 1], DEVICE)
    assert list(duplicates) == [0, 1]
    assert torch.allclose(duplicates[0], both[0])
    assert torch.allclose(duplicates[1], both[1])


def test_capture_residuals_empty_layers(model, task):
    residuals = capture_residuals(model, task["clean"], [], DEVICE)
    assert residuals == {}
    _assert_no_hooks(model)


def test_capture_residuals_removes_hooks_on_error(model, cfg):
    too_long = torch.zeros((1, cfg.block_size + 2), dtype=torch.long)
    with pytest.raises(ValueError):
        capture_residuals(model, too_long, [0, 1], DEVICE)
    _assert_no_hooks(model)


@pytest.mark.parametrize("layers", [[2], [-1], [True], ["0"], 0])
def test_capture_residuals_invalid_layers(model, task, layers):
    with pytest.raises(ValueError):
        capture_residuals(model, task["clean"], layers, DEVICE)


@pytest.mark.parametrize(
    "seq",
    [
        torch.zeros((4,), dtype=torch.long),
        torch.zeros((2, 1), dtype=torch.long),
        torch.zeros((2, 4), dtype=torch.float32),
    ],
)
def test_capture_residuals_invalid_seq(model, seq):
    with pytest.raises(ValueError):
        capture_residuals(model, seq, [0], DEVICE)


def test_run_with_residual_patch_empty_patches_matches_baseline(model, task):
    clean = task["clean"]
    with torch.no_grad():
        baseline, _ = model(clean[:, :-1])
    patched = run_with_residual_patch(
        model, clean, {}, "second", task["lengths"], DEVICE
    )
    assert torch.allclose(patched, baseline, atol=1e-6)
    _assert_no_hooks(model)


def test_run_with_residual_patch_last_layer_second_recovers_clean(model, task):
    clean = task["clean"]
    corrupt = task["corrupt"]
    lengths = task["lengths"]
    last_layer = len(model.blocks) - 1
    with torch.no_grad():
        clean_logits, _ = model(clean[:, :-1])
        corrupt_logits, _ = model(corrupt[:, :-1])
    clean_residuals = capture_residuals(model, clean, [last_layer], DEVICE)
    patched_logits = run_with_residual_patch(
        model, corrupt, clean_residuals, "second", lengths, DEVICE
    )
    for i, length in enumerate(lengths):
        start = length - 1
        end = 2 * length - 1
        assert torch.allclose(
            patched_logits[i, start:end],
            clean_logits[i, start:end],
            atol=1e-5,
        )
        assert torch.allclose(
            patched_logits[i, :start],
            corrupt_logits[i, :start],
            atol=1e-5,
        )
        assert torch.allclose(
            patched_logits[i, end:],
            corrupt_logits[i, end:],
            atol=1e-5,
        )
    clean_accuracy = _second_copy_accuracy(clean_logits, clean, lengths)
    patched_accuracy = _second_copy_accuracy(patched_logits, clean, lengths)
    assert patched_accuracy == pytest.approx(clean_accuracy)
    _assert_no_hooks(model)


def test_run_with_residual_patch_first_and_second_masks(model, task):
    clean = task["clean"]
    corrupt = task["corrupt"]
    lengths = task["lengths"]
    last_layer = len(model.blocks) - 1
    with torch.no_grad():
        clean_logits, _ = model(clean[:, :-1])
        corrupt_logits, _ = model(corrupt[:, :-1])
    clean_residuals = capture_residuals(model, clean, [last_layer], DEVICE)
    first_logits = run_with_residual_patch(
        model, corrupt, clean_residuals, "first", lengths, DEVICE
    )
    second_logits = run_with_residual_patch(
        model, corrupt, clean_residuals, "second", lengths, DEVICE
    )
    all_logits = run_with_residual_patch(
        model, corrupt, clean_residuals, "all", lengths, DEVICE
    )
    for i, length in enumerate(lengths):
        assert torch.allclose(
            first_logits[i, :length],
            clean_logits[i, :length],
            atol=1e-5,
        )
        assert torch.allclose(
            first_logits[i, length:],
            corrupt_logits[i, length:],
            atol=1e-5,
        )
        assert torch.allclose(
            second_logits[i, length - 1 : 2 * length - 1],
            clean_logits[i, length - 1 : 2 * length - 1],
            atol=1e-5,
        )
        assert torch.allclose(
            second_logits[i, : length - 1],
            corrupt_logits[i, : length - 1],
            atol=1e-5,
        )
        assert torch.allclose(
            second_logits[i, 2 * length - 1 :],
            corrupt_logits[i, 2 * length - 1 :],
            atol=1e-5,
        )
    assert torch.allclose(all_logits, clean_logits, atol=1e-5)
    _assert_no_hooks(model)


@pytest.mark.parametrize("layer", [0, 1])
def test_run_with_residual_patch_earlier_layer_all_recovers_clean(
    model, task, layer
):
    clean = task["clean"]
    corrupt = task["corrupt"]
    with torch.no_grad():
        clean_logits, _ = model(clean[:, :-1])
    clean_residuals = capture_residuals(model, clean, [layer], DEVICE)
    patched_logits = run_with_residual_patch(
        model, corrupt, clean_residuals, "all", task["lengths"], DEVICE
    )
    assert torch.allclose(patched_logits, clean_logits, atol=1e-5)


def test_run_with_residual_patch_multiple_layers(model, task):
    clean = task["clean"]
    corrupt = task["corrupt"]
    with torch.no_grad():
        clean_logits, _ = model(clean[:, :-1])
    clean_residuals = capture_residuals(model, clean, [0, 1], DEVICE)
    patched_logits = run_with_residual_patch(
        model, corrupt, clean_residuals, "all", task["lengths"], DEVICE
    )
    assert torch.allclose(patched_logits, clean_logits, atol=1e-5)


def test_run_with_residual_patch_removes_hooks_on_error(model, cfg):
    too_long = torch.zeros((1, cfg.block_size + 2), dtype=torch.long)
    input_len = too_long.shape[1] - 1
    patch = torch.zeros((1, input_len, cfg.n_embd))
    with pytest.raises(ValueError):
        run_with_residual_patch(
            model, too_long, {0: patch}, "all", [1], DEVICE
        )
    _assert_no_hooks(model)


def test_run_with_residual_patch_accepts_tensor_lengths_and_string_device(
    model, task
):
    clean = task["clean"]
    with torch.no_grad():
        baseline, _ = model(clean[:, :-1])
    patched = run_with_residual_patch(
        model,
        clean,
        {},
        "second",
        torch.tensor(task["lengths"], dtype=torch.long),
        "cpu",
    )
    assert torch.allclose(patched, baseline, atol=1e-6)


def test_run_with_residual_patch_invalid_positions(model, task):
    with pytest.raises(ValueError):
        run_with_residual_patch(
            model, task["clean"], {}, "middle", task["lengths"], DEVICE
        )


def test_run_with_residual_patch_invalid_lengths(model, task):
    clean = task["clean"]
    with pytest.raises(ValueError):
        run_with_residual_patch(model, clean, {}, "first", [3, 4], DEVICE)
    with pytest.raises(ValueError):
        run_with_residual_patch(
            model, clean, {}, "first", [0, 4, 5, 6, 2], DEVICE
        )
    with pytest.raises(ValueError):
        run_with_residual_patch(
            model, clean, {}, "second", [3, 4, 5, 7, 2], DEVICE
        )
    with pytest.raises(ValueError):
        run_with_residual_patch(
            model, clean, {}, "first", [3, 4, 5, 13, 2], DEVICE
        )
    with pytest.raises(ValueError):
        run_with_residual_patch(
            model, clean, {}, "first", [3.0, 4, 5, 6, 2], DEVICE
        )
    with pytest.raises(ValueError):
        run_with_residual_patch(
            model, clean, {}, "first", torch.tensor([3.0, 4, 5, 6, 2]), DEVICE
        )


def test_run_with_residual_patch_invalid_patches(model, task):
    clean = task["clean"]
    batch_size, full_len = clean.shape
    input_len = full_len - 1
    good_patch = torch.zeros((batch_size, input_len, model.cfg.n_embd))
    with pytest.raises(ValueError):
        run_with_residual_patch(
            model, clean, {2: good_patch}, "all", task["lengths"], DEVICE
        )
    with pytest.raises(ValueError):
        run_with_residual_patch(
            model, clean, {-1: good_patch}, "all", task["lengths"], DEVICE
        )
    with pytest.raises(ValueError):
        run_with_residual_patch(
            model, clean, {"0": good_patch}, "all", task["lengths"], DEVICE
        )
    with pytest.raises(ValueError):
        run_with_residual_patch(
            model,
            clean,
            {0: good_patch[:, :-1]},
            "all",
            task["lengths"],
            DEVICE,
        )
    with pytest.raises(ValueError):
        run_with_residual_patch(
            model,
            clean,
            {0: good_patch.tolist()},
            "all",
            task["lengths"],
            DEVICE,
        )
    with pytest.raises(ValueError):
        run_with_residual_patch(
            model, clean, [good_patch], "all", task["lengths"], DEVICE
        )


def test_run_patching_experiment_structure_and_formulas(model, task):
    result = run_patching_experiment(model, task, DEVICE, batch_size=2)
    assert set(result) == {
        "clean_accuracy",
        "corrupt_accuracy",
        "layers",
        "first_copy",
        "second_copy",
        "corrupt_to_clean",
        "n_sentences",
    }
    assert result["layers"] == [0, 1]
    assert result["n_sentences"] == task["n_sentences"]
    assert isinstance(result["clean_accuracy"], float)
    assert isinstance(result["corrupt_accuracy"], float)
    assert 0.0 <= result["clean_accuracy"] <= 1.0
    assert 0.0 <= result["corrupt_accuracy"] <= 1.0
    assert set(result["corrupt_to_clean"]) == {"first_copy", "second_copy"}
    denominator = result["clean_accuracy"] - result["corrupt_accuracy"]
    for key in ("first_copy", "second_copy"):
        entries = result[key]
        assert len(entries) == 2
        for layer, entry in zip(result["layers"], entries):
            assert set(entry) == {"layer", "accuracy", "recovery"}
            assert entry["layer"] == layer
            assert isinstance(entry["accuracy"], float)
            assert isinstance(entry["recovery"], float)
            assert 0.0 <= entry["accuracy"] <= 1.0
            assert math.isfinite(entry["recovery"])
            expected = (
                (entry["accuracy"] - result["corrupt_accuracy"]) / denominator
                if denominator != 0.0
                else 0.0
            )
            assert entry["recovery"] == pytest.approx(expected)
        cor_entries = result["corrupt_to_clean"][key]
        assert len(cor_entries) == 2
        for layer, entry in zip(result["layers"], cor_entries):
            assert set(entry) == {"layer", "accuracy", "drop"}
            assert entry["layer"] == layer
            assert isinstance(entry["accuracy"], float)
            assert isinstance(entry["drop"], float)
            assert 0.0 <= entry["accuracy"] <= 1.0
            assert math.isfinite(entry["drop"])
            assert entry["drop"] == pytest.approx(
                result["clean_accuracy"] - entry["accuracy"]
            )
    _assert_no_hooks(model)


def test_run_patching_experiment_matches_circuits_evaluate_copying(model, task):
    expected = evaluate_copying(model, task, DEVICE, batch_size=2)
    result = run_patching_experiment(model, task, DEVICE, batch_size=2)
    assert result["clean_accuracy"] == pytest.approx(
        expected["clean_accuracy"]
    )
    assert result["corrupt_accuracy"] == pytest.approx(
        expected["corrupt_accuracy"]
    )


def test_run_patching_experiment_custom_and_empty_layers(model, task):
    result = run_patching_experiment(
        model, task, DEVICE, layers=[1], batch_size=2
    )
    assert result["layers"] == [1]
    assert [entry["layer"] for entry in result["first_copy"]] == [1]
    assert [entry["layer"] for entry in result["second_copy"]] == [1]
    assert [
        entry["layer"] for entry in result["corrupt_to_clean"]["first_copy"]
    ] == [1]
    assert [
        entry["layer"] for entry in result["corrupt_to_clean"]["second_copy"]
    ] == [1]
    reversed_result = run_patching_experiment(
        model, task, DEVICE, layers=[1, 0], batch_size=2
    )
    assert reversed_result["layers"] == [1, 0]
    assert [entry["layer"] for entry in reversed_result["first_copy"]] == [1, 0]
    duplicates = run_patching_experiment(
        model, task, DEVICE, layers=[1, 1], batch_size=2
    )
    assert duplicates["layers"] == [1]
    empty = run_patching_experiment(
        model, task, DEVICE, layers=[], batch_size=2
    )
    assert empty["layers"] == []
    assert empty["first_copy"] == []
    assert empty["second_copy"] == []
    assert empty["corrupt_to_clean"] == {"first_copy": [], "second_copy": []}


def test_run_patching_experiment_deterministic(model, task):
    first = run_patching_experiment(model, task, DEVICE, batch_size=2)
    second = run_patching_experiment(model, task, DEVICE, batch_size=2)
    _assert_nested_close(first, second)


def test_run_patching_experiment_batch_size_equivalence(model, task):
    all_at_once = run_patching_experiment(model, task, DEVICE, batch_size=64)
    batched = run_patching_experiment(model, task, DEVICE, batch_size=2)
    single = run_patching_experiment(model, task, DEVICE, batch_size=1)
    _assert_nested_close(all_at_once, batched, tol=1e-6)
    _assert_nested_close(all_at_once, single, tol=1e-6)


def test_run_patching_experiment_equal_clean_corrupt(model, task):
    same_task = dict(task)
    same_task["corrupt"] = task["clean"].clone()
    result = run_patching_experiment(model, same_task, DEVICE, batch_size=2)
    assert result["clean_accuracy"] == result["corrupt_accuracy"]
    for key in ("first_copy", "second_copy"):
        for entry in result[key]:
            assert entry["recovery"] == 0.0
    for key in ("first_copy", "second_copy"):
        for entry in result["corrupt_to_clean"][key]:
            assert entry["drop"] == pytest.approx(0.0)


def test_run_patching_experiment_accepts_tensor_lengths(model, task):
    tensor_task = dict(task)
    tensor_task["lengths"] = torch.tensor(task["lengths"], dtype=torch.long)
    expected = run_patching_experiment(model, task, DEVICE, batch_size=2)
    actual = run_patching_experiment(model, tensor_task, DEVICE, batch_size=2)
    _assert_nested_close(actual, expected)


def test_run_patching_experiment_without_n_sentences_key(model, task):
    no_n = dict(task)
    del no_n["n_sentences"]
    result = run_patching_experiment(model, no_n, DEVICE, batch_size=2)
    assert result["n_sentences"] == task["n_sentences"]


def test_run_patching_experiment_missing_keys(model, task):
    for key in ("clean", "corrupt", "lengths", "max_len"):
        broken = dict(task)
        del broken[key]
        with pytest.raises(ValueError):
            run_patching_experiment(model, broken, DEVICE, batch_size=2)


def test_run_patching_experiment_invalid_shapes_and_dtypes(model, task):
    broken = dict(task)
    broken["corrupt"] = task["corrupt"][:, :-1]
    with pytest.raises(ValueError):
        run_patching_experiment(model, broken, DEVICE, batch_size=2)
    broken = dict(task)
    broken["clean"] = task["clean"][0]
    with pytest.raises(ValueError):
        run_patching_experiment(model, broken, DEVICE, batch_size=2)
    broken = dict(task)
    broken["clean"] = task["clean"].float()
    with pytest.raises(ValueError):
        run_patching_experiment(model, broken, DEVICE, batch_size=2)


def test_run_patching_experiment_invalid_lengths_and_max_len(model, task):
    broken = dict(task)
    broken["lengths"] = task["lengths"][:-1]
    with pytest.raises(ValueError):
        run_patching_experiment(model, broken, DEVICE, batch_size=2)
    broken = dict(task)
    broken["lengths"] = [3, 4, 5, 7, 2]
    with pytest.raises(ValueError):
        run_patching_experiment(model, broken, DEVICE, batch_size=2)
    broken = dict(task)
    broken["lengths"] = [3, 4, 5, 6, 0]
    with pytest.raises(ValueError):
        run_patching_experiment(model, broken, DEVICE, batch_size=2)
    broken = dict(task)
    broken["max_len"] = 7
    with pytest.raises(ValueError):
        run_patching_experiment(model, broken, DEVICE, batch_size=2)
    broken = dict(task)
    broken["max_len"] = 0
    with pytest.raises(ValueError):
        run_patching_experiment(model, broken, DEVICE, batch_size=2)


def test_run_patching_experiment_invalid_n_sentences_and_batch_size(model, task):
    broken = dict(task)
    broken["n_sentences"] = task["n_sentences"] + 1
    with pytest.raises(ValueError):
        run_patching_experiment(model, broken, DEVICE, batch_size=2)
    for batch_size in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            run_patching_experiment(model, task, DEVICE, batch_size=batch_size)
    with pytest.raises(ValueError):
        run_patching_experiment(model, task, DEVICE, layers=[2], batch_size=2)
    with pytest.raises(ValueError):
        run_patching_experiment(model, task, DEVICE, layers=[-1], batch_size=2)


def test_run_patching_experiment_empty_task(model):
    empty = {
        "clean": torch.zeros((0, 12), dtype=torch.long),
        "corrupt": torch.zeros((0, 12), dtype=torch.long),
        "lengths": [],
        "max_len": 6,
        "n_sentences": 0,
    }
    with pytest.raises(ValueError):
        run_patching_experiment(model, empty, DEVICE, batch_size=2)


class _CharTokenizer:
    def encode(self, text: str) -> list[int]:
        return [(ord(char) % 30) + 1 for char in text]


def test_run_patching_experiment_with_build_copy_task(model, tmp_path):
    text_path = tmp_path / "stories.txt"
    text_path.write_text(
        "abcd. abcde. abcdef. abcdefg. abc.<|endoftext|>", encoding="utf-8"
    )
    task = build_copy_task(
        text_path,
        _CharTokenizer(),
        n_sentences=5,
        min_tokens=4,
        max_tokens=8,
        seed=0,
    )
    assert "sentences" in task
    result = run_patching_experiment(model, task, DEVICE, batch_size=2)
    assert result["n_sentences"] == 5
    assert result["layers"] == [0, 1]
    assert math.isfinite(result["clean_accuracy"])
    assert math.isfinite(result["corrupt_accuracy"])
