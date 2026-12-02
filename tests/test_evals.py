from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tiny_llm.config import ModelConfig
from tiny_llm.data import BinaryDataset
from tiny_llm.evals import (
    bootstrap_ci,
    evaluate_generation,
    evaluate_name_task,
    evaluate_perplexity,
    load_prompts_from_text,
)
from tiny_llm.model import GPT

EOT = "<|endoftext|>"


def _tiny_model(
    vocab_size: int = 32, block_size: int = 16, seed: int = 0
) -> GPT:
    cfg = ModelConfig(
        vocab_size=vocab_size,
        block_size=block_size,
        n_layer=1,
        n_head=2,
        n_embd=16,
        dropout=0.0,
        tie_weights=True,
    )
    torch.manual_seed(seed)
    return GPT(cfg)


class _StubTokenizer:
    def __init__(self, vocab_size: int = 32) -> None:
        self.pieces = [f"t{i}" for i in range(vocab_size)]

    def encode(self, text: str) -> list[int]:
        return [ord(char) % len(self.pieces) for char in text]

    def decode(self, ids) -> str:
        return "".join(self.pieces[int(token_id)] for token_id in ids)


class _ConstantTokenModel(nn.Module):
    def __init__(self, vocab_size: int, token_id: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.token_id = token_id
        self.cfg = ModelConfig(
            vocab_size=vocab_size,
            block_size=16,
            n_layer=1,
            n_head=1,
            n_embd=8,
        )

    def forward(self, idx: torch.Tensor):
        batch, length = idx.shape
        logits = torch.full(
            (batch, length, self.vocab_size), -10.0, device=idx.device
        )
        logits[:, :, self.token_id] = 10.0
        return logits, None


def _example(
    prompt_ids: list[int],
    target_ids: list[int],
    answer: str,
    prompt: str = "prompt",
) -> dict:
    return {
        "prompt": prompt,
        "answer": answer,
        "prompt_ids": prompt_ids,
        "target_ids": target_ids,
        "input_ids": prompt_ids + target_ids,
        "labels": [-100] * len(prompt_ids) + target_ids,
    }


def _write_val_bin(
    path: Path,
    n_tokens: int = 256,
    vocab_size: int = 32,
    seed: int = 0,
) -> Path:
    rng = np.random.default_rng(seed)
    tokens = rng.integers(0, vocab_size, size=n_tokens, dtype=np.uint16)
    path.parent.mkdir(parents=True, exist_ok=True)
    tokens.tofile(path)
    return path


def _write_prompt_file(tmp_path: Path) -> Path:
    docs = [
        (
            "Once upon a time a little girl named Lily went to the park. "
            "She played all day."
        ),
        "A boy named Tom ran fast! He was very happy.",
        "Short one.",
        (
            "Once upon a time a little girl named Lily went to the park. "
            "Another ending."
        ),
        (
            "This is a very long sentence with way too many words in it to be "
            "kept by the filter because it exceeds the maximum word count "
            "limit for prompts."
        ),
        "No terminator here at all just a bunch of words",
        "Who is there? She asked.",
        "The little dog barked loudly at the big brown cat.",
        "   \n\t  ",
        (
            "One two three four five six seven eight nine ten eleven twelve "
            "thirteen fourteen fifteen sixteen seventeen eighteen nineteen "
            "twenty twentyone twentytwo twentythree twentyfour twentyfive."
        ),
    ]
    path = tmp_path / "prompts.txt"
    path.write_text(EOT.join(docs), encoding="utf-8")
    return path


def test_bootstrap_ci_known_mean_and_keys():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    result = bootstrap_ci(values, n_resamples=500, seed=42)
    assert set(result) == {
        "estimate",
        "low",
        "high",
        "confidence",
        "n",
        "n_resamples",
    }
    assert result["estimate"] == pytest.approx(3.0)
    assert result["confidence"] == pytest.approx(0.95)
    assert result["n"] == 5
    assert result["n_resamples"] == 500
    assert result["low"] <= result["estimate"] <= result["high"]
    assert result["low"] < result["high"]
    for key in ("estimate", "low", "high", "confidence"):
        assert isinstance(result[key], float)


def test_bootstrap_ci_deterministic_and_seed_sensitive():
    values = [0.5, 1.5, 2.0, 4.0, 8.0, 16.0]
    first = bootstrap_ci(values, n_resamples=300, seed=7)
    second = bootstrap_ci(values, n_resamples=300, seed=7)
    assert first == second
    other = bootstrap_ci(values, n_resamples=300, seed=8)
    assert other["estimate"] == first["estimate"]
    assert (other["low"], other["high"]) != (first["low"], first["high"])


def test_bootstrap_ci_all_equal_values():
    result = bootstrap_ci([2.5, 2.5, 2.5, 2.5], n_resamples=200, seed=1)
    assert result["estimate"] == 2.5
    assert result["low"] == 2.5
    assert result["high"] == 2.5


def test_bootstrap_ci_single_value():
    result = bootstrap_ci([7.0], n_resamples=100, seed=1)
    assert result["estimate"] == 7.0
    assert result["low"] == 7.0
    assert result["high"] == 7.0
    assert result["n"] == 1


def test_bootstrap_ci_custom_statistic():
    values = [1.0, 2.0, 3.0, 4.0]
    result = bootstrap_ci(
        values, statistic=lambda xs: max(xs), n_resamples=300, seed=3
    )
    assert result["estimate"] == 4.0
    assert 1.0 <= result["low"] <= result["high"] <= 4.0
    assert result["low"] < result["high"]


def test_bootstrap_ci_confidence_monotonic():
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    narrow = bootstrap_ci(values, n_resamples=500, confidence=0.80, seed=11)
    wide = bootstrap_ci(values, n_resamples=500, confidence=0.99, seed=11)
    assert narrow["confidence"] == pytest.approx(0.80)
    assert wide["confidence"] == pytest.approx(0.99)
    assert wide["low"] <= narrow["low"] <= narrow["high"] <= wide["high"]


@pytest.mark.parametrize("values", [[], ()])
def test_bootstrap_ci_rejects_empty(values):
    with pytest.raises(ValueError):
        bootstrap_ci(values)


@pytest.mark.parametrize("n_resamples", [0, -1, -100])
def test_bootstrap_ci_rejects_bad_resamples(n_resamples):
    with pytest.raises(ValueError):
        bootstrap_ci([1.0, 2.0], n_resamples=n_resamples)


@pytest.mark.parametrize("confidence", [0.0, 1.0, -0.1, 1.1])
def test_bootstrap_ci_rejects_bad_confidence(confidence):
    with pytest.raises(ValueError):
        bootstrap_ci([1.0, 2.0], confidence=confidence)


def test_evaluate_perplexity_matches_manual_cross_entropy(tmp_path):
    model = _tiny_model(vocab_size=32, block_size=8, seed=0)
    val_path = _write_val_bin(
        tmp_path / "val.bin", n_tokens=200, vocab_size=32, seed=1
    )
    result = evaluate_perplexity(
        model,
        tmp_path,
        "cpu",
        block_size=8,
        batch_size=4,
        max_batches=5,
        seed=123,
    )
    assert set(result) == {
        "loss",
        "perplexity",
        "n_tokens",
        "n_batches",
        "batch_size",
        "block_size",
        "batch_losses",
        "ci",
    }
    assert result["n_batches"] == 5
    assert result["batch_size"] == 4
    assert result["block_size"] == 8
    assert result["n_tokens"] == 5 * 4 * 8
    assert len(result["batch_losses"]) == 5
    assert result["loss"] == pytest.approx(sum(result["batch_losses"]) / 5)
    assert result["perplexity"] == pytest.approx(math.exp(result["loss"]))
    assert result["ci"]["estimate"] == pytest.approx(result["loss"])
    assert result["ci"]["n"] == 5
    assert result["ci"]["n_resamples"] == 2000
    assert result["ci"]["low"] <= result["loss"] <= result["ci"]["high"]
    assert not model.training

    dataset = BinaryDataset(val_path, 8, device="cpu")
    generator = torch.Generator().manual_seed(123)
    manual_losses = []
    with torch.no_grad():
        for _ in range(5):
            x, y = dataset.get_batch(4, generator=generator)
            logits, _ = model(x)
            manual = F.cross_entropy(logits.reshape(-1, 32), y.reshape(-1))
            manual_losses.append(float(manual.item()))
    for actual, expected in zip(result["batch_losses"], manual_losses):
        assert actual == pytest.approx(expected, abs=1e-4)
    assert result["loss"] == pytest.approx(sum(manual_losses) / 5, abs=1e-4)


def test_evaluate_perplexity_deterministic_and_default_block_size(tmp_path):
    model = _tiny_model(vocab_size=32, block_size=8, seed=0)
    _write_val_bin(tmp_path / "val.bin", n_tokens=200, vocab_size=32, seed=1)
    first = evaluate_perplexity(
        model, tmp_path, "cpu", batch_size=3, max_batches=4, seed=99
    )
    second = evaluate_perplexity(
        model, tmp_path, "cpu", batch_size=3, max_batches=4, seed=99
    )
    assert first == second
    assert first["block_size"] == 8
    assert first["n_tokens"] == 4 * 3 * 8
    other = evaluate_perplexity(
        model, tmp_path, "cpu", batch_size=3, max_batches=4, seed=100
    )
    assert other["batch_losses"] != first["batch_losses"]


def test_evaluate_perplexity_missing_file(tmp_path):
    model = _tiny_model(vocab_size=32, block_size=8, seed=0)
    with pytest.raises(FileNotFoundError):
        evaluate_perplexity(model, tmp_path, "cpu")


def test_evaluate_perplexity_rejects_bad_args(tmp_path):
    model = _tiny_model(vocab_size=32, block_size=8, seed=0)
    _write_val_bin(tmp_path / "val.bin", n_tokens=200, vocab_size=32, seed=1)
    with pytest.raises(ValueError):
        evaluate_perplexity(model, tmp_path, "cpu", block_size=0)
    with pytest.raises(ValueError):
        evaluate_perplexity(model, tmp_path, "cpu", block_size=9)
    with pytest.raises(ValueError):
        evaluate_perplexity(model, tmp_path, "cpu", batch_size=0)
    with pytest.raises(ValueError):
        evaluate_perplexity(model, tmp_path, "cpu", max_batches=0)


def test_evaluate_perplexity_too_short_val_bin(tmp_path):
    model = _tiny_model(vocab_size=32, block_size=8, seed=0)
    _write_val_bin(tmp_path / "val.bin", n_tokens=4, vocab_size=32, seed=1)
    with pytest.raises(ValueError):
        evaluate_perplexity(model, tmp_path, "cpu", block_size=8)


def test_evaluate_name_task_accuracy_records_and_loss():
    model = _tiny_model(vocab_size=32, block_size=16, seed=0)
    tokenizer = _StubTokenizer(vocab_size=32)
    raw_examples = [
        _example([1, 2, 3], [4, 5], "placeholder", prompt="p0"),
        _example([6, 7], [8], "placeholder", prompt="p1"),
        _example([9, 10, 11], [12, 13, 14], "placeholder", prompt="p2"),
    ]
    baseline = evaluate_name_task(
        model,
        tokenizer,
        raw_examples,
        "cpu",
        block_size=16,
        max_new_tokens=3,
        batch_size=2,
    )
    predictions = [record["prediction"] for record in baseline["records"]]
    assert all(prediction for prediction in predictions)

    examples = [
        _example([1, 2, 3], [4, 5], predictions[0].upper(), prompt="p0"),
        _example([6, 7], [8], predictions[1] + "x", prompt="p1"),
        _example([9, 10, 11], [12, 13, 14], "definitely wrong", prompt="p2"),
    ]
    result = evaluate_name_task(
        model,
        tokenizer,
        examples,
        "cpu",
        block_size=16,
        max_new_tokens=3,
        batch_size=2,
    )
    assert set(result) == {
        "accuracy",
        "n_examples",
        "n_correct",
        "target_loss",
        "target_perplexity",
        "accuracy_ci",
        "records",
    }
    assert result["n_examples"] == 3
    assert result["n_correct"] == 1
    assert result["accuracy"] == pytest.approx(1.0 / 3.0)
    assert result["target_loss"] > 0.0
    assert result["target_perplexity"] == pytest.approx(
        math.exp(result["target_loss"])
    )
    ci = result["accuracy_ci"]
    assert set(ci) == {
        "estimate",
        "low",
        "high",
        "confidence",
        "n",
        "n_resamples",
    }
    assert ci["estimate"] == pytest.approx(result["accuracy"])
    assert ci["n"] == 3
    assert ci["low"] <= result["accuracy"] <= ci["high"]

    records = result["records"]
    assert len(records) == 3
    for record in records:
        assert set(record) == {
            "prompt",
            "answer",
            "prediction",
            "correct",
            "hit_token_limit",
            "target_loss",
            "target_tokens",
        }
    assert records[0]["prompt"] == "p0"
    assert records[0]["prediction"] == predictions[0]
    assert records[0]["answer"] == predictions[0].upper()
    assert records[0]["correct"] is True
    assert records[1]["correct"] is False
    assert records[2]["correct"] is False
    assert [record["target_tokens"] for record in records] == [2, 1, 3]
    assert all(record["hit_token_limit"] is True for record in records)
    assert all(record["target_loss"] is not None for record in records)
    weighted = sum(
        record["target_loss"] * record["target_tokens"] for record in records
    ) / sum(record["target_tokens"] for record in records)
    assert result["target_loss"] == pytest.approx(weighted)

    example = examples[0]
    with torch.no_grad():
        logits, _ = model(torch.tensor([example["input_ids"]]))
        manual = F.cross_entropy(
            logits[:, :-1].reshape(-1, 32),
            torch.tensor([example["labels"]])[:, 1:].reshape(-1),
            ignore_index=-100,
        )
    assert records[0]["target_loss"] == pytest.approx(
        float(manual.item()), abs=1e-5
    )


def test_evaluate_name_task_batch_size_consistency():
    model = _tiny_model(vocab_size=32, block_size=16, seed=0)
    tokenizer = _StubTokenizer(vocab_size=32)
    examples = [
        _example([1, 2, 3], [4, 5], "t4t5", prompt="p0"),
        _example([6, 7], [8], "t8", prompt="p1"),
        _example([9, 10, 11], [12, 13, 14], "t12t13t14", prompt="p2"),
    ]
    batched = evaluate_name_task(
        model,
        tokenizer,
        examples,
        "cpu",
        block_size=16,
        max_new_tokens=3,
        batch_size=3,
    )
    single = evaluate_name_task(
        model,
        tokenizer,
        examples,
        "cpu",
        block_size=16,
        max_new_tokens=3,
        batch_size=1,
    )
    for batched_record, single_record in zip(
        batched["records"], single["records"]
    ):
        assert batched_record["prediction"] == single_record["prediction"]
        assert batched_record["correct"] == single_record["correct"]
        assert (
            batched_record["hit_token_limit"]
            == single_record["hit_token_limit"]
        )
        assert (
            batched_record["target_tokens"] == single_record["target_tokens"]
        )
        assert batched_record["target_loss"] == pytest.approx(
            single_record["target_loss"], abs=1e-5
        )
    assert batched["accuracy"] == single["accuracy"]
    assert batched["target_loss"] == pytest.approx(
        single["target_loss"], abs=1e-5
    )


def test_evaluate_name_task_hit_token_limit_and_eos():
    tokenizer = _StubTokenizer(vocab_size=32)
    model = _ConstantTokenModel(vocab_size=32, token_id=5)
    examples = [_example([1, 2], [5], "t5", prompt="p")]

    no_eos = evaluate_name_task(
        model,
        tokenizer,
        examples,
        "cpu",
        block_size=16,
        max_new_tokens=4,
        batch_size=1,
        eos_id=None,
    )
    record = no_eos["records"][0]
    assert record["prediction"] == "t5t5t5t5"
    assert record["hit_token_limit"] is True
    assert record["correct"] is False

    with_eos = evaluate_name_task(
        model,
        tokenizer,
        examples,
        "cpu",
        block_size=16,
        max_new_tokens=4,
        batch_size=1,
        eos_id=5,
    )
    record = with_eos["records"][0]
    assert record["prediction"] == ""
    assert record["hit_token_limit"] is False

    other_eos = evaluate_name_task(
        model,
        tokenizer,
        examples,
        "cpu",
        block_size=16,
        max_new_tokens=4,
        batch_size=1,
        eos_id=6,
    )
    record = other_eos["records"][0]
    assert record["prediction"] == "t5t5t5t5"
    assert record["hit_token_limit"] is True


def test_evaluate_name_task_no_target_tokens():
    tokenizer = _StubTokenizer(vocab_size=32)
    model = _ConstantTokenModel(vocab_size=32, token_id=5)
    examples = [
        {
            "prompt": "p",
            "answer": "",
            "prompt_ids": [1, 2],
            "target_ids": [],
            "input_ids": [1, 2],
            "labels": [-100, -100],
        }
    ]
    result = evaluate_name_task(
        model,
        tokenizer,
        examples,
        "cpu",
        block_size=16,
        max_new_tokens=2,
        batch_size=1,
    )
    assert result["target_loss"] == 0.0
    assert result["target_perplexity"] == 1.0
    record = result["records"][0]
    assert record["target_loss"] is None
    assert record["target_tokens"] == 0
    assert record["prediction"] == "t5t5"
    assert record["correct"] is False


def test_evaluate_name_task_zero_new_tokens():
    tokenizer = _StubTokenizer(vocab_size=32)
    model = _ConstantTokenModel(vocab_size=32, token_id=5)
    examples = [_example([1, 2], [5], "")]
    result = evaluate_name_task(
        model,
        tokenizer,
        examples,
        "cpu",
        block_size=16,
        max_new_tokens=0,
        batch_size=1,
    )
    record = result["records"][0]
    assert record["prediction"] == ""
    assert record["correct"] is True
    assert record["hit_token_limit"] is True


def test_evaluate_name_task_rejects_bad_inputs():
    tokenizer = _StubTokenizer(vocab_size=32)
    model = _ConstantTokenModel(vocab_size=32, token_id=5)
    with pytest.raises(ValueError):
        evaluate_name_task(model, tokenizer, [], "cpu")
    example = _example([1, 2], [5], "t5")
    with pytest.raises(ValueError):
        evaluate_name_task(model, tokenizer, [example], "cpu", batch_size=0)
    with pytest.raises(ValueError):
        evaluate_name_task(
            model, tokenizer, [example], "cpu", max_new_tokens=-1
        )
    with pytest.raises(ValueError):
        evaluate_name_task(model, tokenizer, [example], "cpu", block_size=0)


def test_evaluate_generation_records_and_determinism():
    model = _tiny_model(vocab_size=32, block_size=16, seed=0)
    tokenizer = _StubTokenizer(vocab_size=32)
    prompts = ["hello", "world"]
    kwargs = {
        "max_new_tokens": 6,
        "temperature": 0.8,
        "top_k": 10,
        "top_p": 0.9,
        "seed": 42,
    }
    first = evaluate_generation(model, tokenizer, prompts, "cpu", **kwargs)
    second = evaluate_generation(model, tokenizer, prompts, "cpu", **kwargs)
    assert first == second
    assert len(first) == 2
    for prompt, record in zip(prompts, first):
        assert set(record) == {
            "prompt",
            "prompt_ids",
            "continuation_ids",
            "continuation",
            "seed",
        }
        assert record["prompt"] == prompt
        assert record["prompt_ids"] == tokenizer.encode(prompt)
        assert len(record["continuation_ids"]) == 6
        assert record["continuation"] == tokenizer.decode(
            record["continuation_ids"]
        )
        assert record["seed"] == 42
    assert not model.training


def test_evaluate_generation_per_prompt_seeding():
    model = _tiny_model(vocab_size=32, block_size=16, seed=0)
    tokenizer = _StubTokenizer(vocab_size=32)
    kwargs = {
        "max_new_tokens": 5,
        "temperature": 1.0,
        "top_k": None,
        "top_p": None,
        "seed": 7,
    }
    pair = evaluate_generation(
        model, tokenizer, ["hello", "world"], "cpu", **kwargs
    )
    single = evaluate_generation(model, tokenizer, ["hello"], "cpu", **kwargs)
    assert pair[0]["continuation_ids"] == single[0]["continuation_ids"]
    assert pair[0]["continuation"] == single[0]["continuation"]


def test_evaluate_generation_seed_changes_samples():
    model = _tiny_model(vocab_size=32, block_size=16, seed=0)
    tokenizer = _StubTokenizer(vocab_size=32)
    first = evaluate_generation(
        model,
        tokenizer,
        ["hello"],
        "cpu",
        max_new_tokens=8,
        temperature=1.0,
        top_k=None,
        top_p=None,
        seed=1,
    )
    second = evaluate_generation(
        model,
        tokenizer,
        ["hello"],
        "cpu",
        max_new_tokens=8,
        temperature=1.0,
        top_k=None,
        top_p=None,
        seed=2,
    )
    assert first[0]["continuation_ids"] != second[0]["continuation_ids"]


def test_evaluate_generation_empty_prompt_and_empty_list():
    model = _tiny_model(vocab_size=32, block_size=16, seed=0)
    tokenizer = _StubTokenizer(vocab_size=32)
    results = evaluate_generation(
        model, tokenizer, [""], "cpu", max_new_tokens=4, seed=3
    )
    assert results[0]["prompt"] == ""
    assert results[0]["prompt_ids"] == [0]
    assert len(results[0]["continuation_ids"]) == 4
    assert evaluate_generation(model, tokenizer, [], "cpu") == []


def test_evaluate_generation_zero_tokens_and_bad_args():
    model = _tiny_model(vocab_size=32, block_size=16, seed=0)
    tokenizer = _StubTokenizer(vocab_size=32)
    results = evaluate_generation(
        model, tokenizer, ["hello"], "cpu", max_new_tokens=0, seed=3
    )
    assert results[0]["continuation_ids"] == []
    assert results[0]["continuation"] == ""
    with pytest.raises(ValueError):
        evaluate_generation(
            model, tokenizer, ["hello"], "cpu", max_new_tokens=-1
        )


def test_load_prompts_from_text_filters_dedupes_and_limits(tmp_path):
    path = _write_prompt_file(tmp_path)
    prompts = load_prompts_from_text(
        path, n_prompts=10, min_words=6, max_words=24, seed=1337
    )
    expected = {
        "Once upon a time a little girl named Lily went to the park.",
        "A boy named Tom ran fast!",
        "No terminator here at all just a bunch of words",
        "The little dog barked loudly at the big brown cat.",
    }
    assert set(prompts) == expected
    assert len(prompts) == 4
    assert len(set(prompts)) == 4
    for prompt in prompts:
        assert prompt == prompt.strip()
        assert EOT not in prompt
        assert 6 <= len(prompt.split()) <= 24
    limited = load_prompts_from_text(path, n_prompts=2, seed=1337)
    assert limited == prompts[:2]


def test_load_prompts_from_text_deterministic_order(tmp_path):
    path = _write_prompt_file(tmp_path)
    first = load_prompts_from_text(path, n_prompts=4, seed=42)
    second = load_prompts_from_text(path, n_prompts=4, seed=42)
    assert first == second
    other = load_prompts_from_text(path, n_prompts=4, seed=43)
    assert set(other) == set(first)
    assert other != first


def test_load_prompts_from_text_word_count_bounds(tmp_path):
    path = _write_prompt_file(tmp_path)
    only_six = load_prompts_from_text(
        path, n_prompts=10, min_words=6, max_words=6, seed=1
    )
    assert only_six == ["A boy named Tom ran fast!"]
    only_ten = load_prompts_from_text(
        path, n_prompts=10, min_words=10, max_words=10, seed=1
    )
    assert set(only_ten) == {
        "No terminator here at all just a bunch of words",
        "The little dog barked loudly at the big brown cat.",
    }


def test_load_prompts_from_text_first_sentence_extraction(tmp_path):
    text = EOT.join(
        [
            (
                "  \n First sentence has six words here! "
                "Second sentence is ignored."
            ),
            "Question sentence with six words here? Answer follows.",
            "A sentence without any terminator at all",
        ]
    )
    path = tmp_path / "prompts.txt"
    path.write_text(text, encoding="utf-8")
    prompts = load_prompts_from_text(
        path, n_prompts=10, min_words=6, max_words=24, seed=0
    )
    assert set(prompts) == {
        "First sentence has six words here!",
        "Question sentence with six words here?",
        "A sentence without any terminator at all",
    }


def test_load_prompts_from_text_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_prompts_from_text(tmp_path / "missing.txt")
    path = _write_prompt_file(tmp_path)
    with pytest.raises(ValueError):
        load_prompts_from_text(path, n_prompts=0)
    with pytest.raises(ValueError):
        load_prompts_from_text(path, n_prompts=-3)
    with pytest.raises(ValueError):
        load_prompts_from_text(path, min_words=10, max_words=5)
    with pytest.raises(ValueError):
        load_prompts_from_text(path, min_words=-1)
