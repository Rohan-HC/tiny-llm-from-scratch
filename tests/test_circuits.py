from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from tiny_llm.circuits import (
    _forward_with_attention,
    attention_patterns,
    build_copy_task,
    evaluate_copying,
    head_scores,
    load_sentences,
)
from tiny_llm.config import ModelConfig
from tiny_llm.model import GPT

EOT = "<|endoftext|>"

_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "red": 16,
    "blue": 17,
    "green": 18,
    "cat": 19,
    "dog": 20,
    "bird": 21,
    "fish": 22,
    "sun": 23,
    "moon": 24,
    "star": 25,
    "alpha": 26,
    "beta": 27,
    "gamma": 28,
    "delta": 29,
    "epsilon": 30,
    "tiny": 31,
}


class _WordTokenizer:
    """Whitespace tokenizer with a deterministic word-to-id map."""

    def __init__(self, vocab: dict[str, int] | None = None) -> None:
        self.vocab = dict(vocab or {})
        self._next_id = max(self.vocab.values(), default=0) + 1

    @staticmethod
    def _normalize(word: str) -> str:
        return word.strip(".,!?").lower()

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for word in text.split():
            key = self._normalize(word)
            if not key:
                continue
            if key not in self.vocab:
                self.vocab[key] = self._next_id
                self._next_id += 1
            ids.append(self.vocab[key])
        return ids

    def decode(self, ids: list[int]) -> str:
        inverse = {value: key for key, value in self.vocab.items()}
        return " ".join(inverse[int(token_id)] for token_id in ids)


class _SelectiveTokenizer:
    """Returns no tokens for one designated sentence, otherwise word ids."""

    def __init__(self, empty_sentence: str, vocab: dict[str, int]) -> None:
        self.empty_sentence = empty_sentence
        self._inner = _WordTokenizer(vocab)

    def encode(self, text: str) -> list[int]:
        if text == self.empty_sentence:
            return []
        return self._inner.encode(text)


class _OffsetCopyModel(nn.Module):
    """Predicts the token ``offset`` positions earlier in the input."""

    def __init__(self, vocab_size: int = 32, offset: int = 3) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.offset = offset
        self.cfg = ModelConfig(
            vocab_size=vocab_size,
            block_size=16,
            n_layer=1,
            n_head=1,
            n_embd=8,
        )

    def forward(self, idx: torch.Tensor):
        batch, length = idx.shape
        logits = torch.zeros(
            (batch, length, self.vocab_size), device=idx.device
        )
        rows = torch.arange(batch, device=idx.device)
        for position in range(length):
            if position >= self.offset:
                target = idx[:, position - self.offset]
            else:
                target = torch.zeros(
                    batch, dtype=torch.long, device=idx.device
                )
            logits[rows, position, target] = 10.0
        return logits, None


def _tiny_model(
    vocab_size: int = 32,
    block_size: int = 16,
    n_layer: int = 2,
    n_head: int = 2,
    n_embd: int = 16,
    dropout: float = 0.0,
    seed: int = 0,
) -> GPT:
    cfg = ModelConfig(
        vocab_size=vocab_size,
        block_size=block_size,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        dropout=dropout,
        tie_weights=True,
    )
    torch.manual_seed(seed)
    return GPT(cfg)


def _write_text(
    tmp_path: Path, docs: list[str], name: str = "text.txt"
) -> Path:
    path = tmp_path / name
    path.write_text(EOT.join(docs), encoding="utf-8")
    return path


def _task_from_sentences(sentences: list[list[int]]) -> dict:
    lengths = [len(sentence) for sentence in sentences]
    max_len = max(lengths)
    n = len(sentences)
    clean = torch.zeros((n, 2 * max_len), dtype=torch.long)
    corrupt = torch.zeros((n, 2 * max_len), dtype=torch.long)
    for index, sentence in enumerate(sentences):
        length = lengths[index]
        if length == 0:
            continue
        tensor = torch.tensor(sentence, dtype=torch.long)
        clean[index, :length] = tensor
        clean[index, length : 2 * length] = tensor
        next_sentence = sentences[(index + 1) % n]
        if next_sentence:
            first_copy = (
                next_sentence * (length // len(next_sentence) + 1)
            )[:length]
        else:
            first_copy = [0] * length
        corrupt[index, :length] = torch.tensor(first_copy, dtype=torch.long)
        corrupt[index, length : 2 * length] = tensor
    return {
        "sentences": sentences,
        "clean": clean,
        "corrupt": corrupt,
        "lengths": lengths,
        "max_len": max_len,
        "n_sentences": n,
    }


def test_load_sentences_filters_splits_and_dedupes(tmp_path):
    docs = [
        "One two three four five. Six seven eight nine ten! Tiny.",
        "One two three four five. One  two three four five. "
        "Alpha beta gamma delta epsilon.",
        "   ",
    ]
    path = _write_text(tmp_path, docs)
    tokenizer = _WordTokenizer()
    sentences = load_sentences(
        path, tokenizer, n_sentences=3, min_tokens=3, max_tokens=6, seed=0
    )
    assert len(sentences) == 3
    assert {tokenizer.decode(ids) for ids in sentences} == {
        "one two three four five",
        "six seven eight nine ten",
        "alpha beta gamma delta epsilon",
    }


def test_load_sentences_token_length_bounds(tmp_path):
    path = _write_text(tmp_path, ["A b c. D e f g. H i j k l m n."])
    tokenizer = _WordTokenizer()
    short = load_sentences(
        path, tokenizer, n_sentences=2, min_tokens=3, max_tokens=4, seed=0
    )
    assert sorted(len(ids) for ids in short) == [3, 4]
    long = load_sentences(
        path, tokenizer, n_sentences=2, min_tokens=4, max_tokens=7, seed=0
    )
    assert sorted(len(ids) for ids in long) == [4, 7]
    with pytest.raises(ValueError):
        load_sentences(
            path, tokenizer, n_sentences=3, min_tokens=3, max_tokens=4, seed=0
        )


def test_load_sentences_splits_on_sentence_punctuation(tmp_path):
    path = _write_text(
        tmp_path,
        [
            "First sentence here! Second sentence here? "
            "Third sentence here.\nFourth sentence here."
        ],
    )
    tokenizer = _WordTokenizer()
    sentences = load_sentences(
        path, tokenizer, n_sentences=4, min_tokens=3, max_tokens=3, seed=0
    )
    assert {tokenizer.decode(ids) for ids in sentences} == {
        "first sentence here",
        "second sentence here",
        "third sentence here",
        "fourth sentence here",
    }


def test_load_sentences_deterministic_and_seed_sensitive(tmp_path):
    docs = [
        f"Word{i} alpha beta gamma delta." for i in range(10)
    ]
    path = _write_text(tmp_path, docs)
    tokenizer = _WordTokenizer()
    first = load_sentences(
        path, tokenizer, n_sentences=5, min_tokens=3, max_tokens=6, seed=42
    )
    second = load_sentences(
        path, tokenizer, n_sentences=5, min_tokens=3, max_tokens=6, seed=42
    )
    assert first == second
    assert len(first) == 5
    all_sentences = load_sentences(
        path, tokenizer, n_sentences=10, min_tokens=3, max_tokens=6, seed=42
    )
    assert first == all_sentences[:5]
    other = load_sentences(
        path, tokenizer, n_sentences=5, min_tokens=3, max_tokens=6, seed=43
    )
    assert other != first


def test_load_sentences_errors(tmp_path):
    path = _write_text(tmp_path, ["One two three. Four five six."])
    tokenizer = _WordTokenizer()
    with pytest.raises(FileNotFoundError):
        load_sentences(tmp_path / "missing.txt", tokenizer, n_sentences=1)
    with pytest.raises(ValueError):
        load_sentences(path, tokenizer, n_sentences=0)
    with pytest.raises(ValueError):
        load_sentences(path, tokenizer, n_sentences=1, min_tokens=-1)
    with pytest.raises(ValueError):
        load_sentences(
            path, tokenizer, n_sentences=1, min_tokens=5, max_tokens=4
        )
    with pytest.raises(ValueError):
        load_sentences(path, tokenizer, n_sentences=3)


def test_build_copy_task_shapes_and_contents(tmp_path):
    docs = [
        "One two three four five. Six seven eight. "
        "Nine ten eleven twelve thirteen fourteen fifteen.",
        "Red blue green. Cat dog bird fish.",
    ]
    path = _write_text(tmp_path, docs)
    tokenizer = _WordTokenizer(_WORDS)
    task = build_copy_task(
        path, tokenizer, n_sentences=5, min_tokens=3, max_tokens=7, seed=7
    )
    assert set(task) == {
        "sentences",
        "clean",
        "corrupt",
        "lengths",
        "max_len",
        "n_sentences",
    }
    sentences = task["sentences"]
    assert len(sentences) == 5
    assert task["n_sentences"] == 5
    assert task["lengths"] == [len(sentence) for sentence in sentences]
    max_len = max(task["lengths"])
    assert task["max_len"] == max_len
    assert task["clean"].shape == (5, 2 * max_len)
    assert task["corrupt"].shape == (5, 2 * max_len)
    assert task["clean"].dtype == torch.long
    assert task["corrupt"].dtype == torch.long
    for index, sentence in enumerate(sentences):
        length = len(sentence)
        padding = [0] * (2 * max_len - 2 * length)
        assert task["clean"][index, :length].tolist() == sentence
        assert task["clean"][index, length : 2 * length].tolist() == sentence
        assert task["clean"][index, 2 * length :].tolist() == padding
        next_sentence = sentences[(index + 1) % 5]
        expected_first = (
            next_sentence * (length // len(next_sentence) + 1)
        )[:length]
        assert task["corrupt"][index, :length].tolist() == expected_first
        assert task["corrupt"][index, length : 2 * length].tolist() == sentence
        assert task["corrupt"][index, 2 * length :].tolist() == padding


def test_build_copy_task_handles_empty_sentence(tmp_path):
    path = _write_text(tmp_path, ["Empty. One two three."])
    tokenizer = _SelectiveTokenizer("Empty.", _WORDS)
    task = build_copy_task(
        path, tokenizer, n_sentences=2, min_tokens=0, max_tokens=10, seed=0
    )
    assert sorted(task["lengths"]) == [0, 3]
    assert task["max_len"] == 3
    assert task["clean"].shape == (2, 6)
    for index, length in enumerate(task["lengths"]):
        if length == 0:
            assert task["clean"][index].tolist() == [0] * 6
            assert task["corrupt"][index].tolist() == [0] * 6
        else:
            assert task["clean"][index].tolist() == [1, 2, 3, 1, 2, 3]
            assert task["corrupt"][index].tolist() == [0, 0, 0, 1, 2, 3]


def test_build_copy_task_deterministic_and_errors(tmp_path):
    path = _write_text(
        tmp_path, ["One two three four. Five six seven eight."]
    )
    tokenizer = _WordTokenizer(_WORDS)
    first = build_copy_task(
        path, tokenizer, n_sentences=2, min_tokens=4, max_tokens=4, seed=3
    )
    second = build_copy_task(
        path, tokenizer, n_sentences=2, min_tokens=4, max_tokens=4, seed=3
    )
    assert first["sentences"] == second["sentences"]
    assert torch.equal(first["clean"], second["clean"])
    assert torch.equal(first["corrupt"], second["corrupt"])
    with pytest.raises(FileNotFoundError):
        build_copy_task(tmp_path / "missing.txt", tokenizer, n_sentences=1)
    with pytest.raises(ValueError):
        build_copy_task(
            path, tokenizer, n_sentences=3, min_tokens=4, max_tokens=4, seed=3
        )


def test_evaluate_copying_exact_with_offset_copy_model():
    sentences = [
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [9, 10, 11, 12],
        [13, 14, 15, 16],
    ]
    task = _task_from_sentences(sentences)
    model = _OffsetCopyModel(vocab_size=32, offset=3)
    result = evaluate_copying(model, task, "cpu", batch_size=2)
    assert set(result) == {
        "clean_accuracy",
        "corrupt_accuracy",
        "first_copy_accuracy",
        "copying_advantage",
        "clean_ci",
        "corrupt_ci",
        "advantage_ci",
        "n_sentences",
        "records",
    }
    assert result["clean_accuracy"] == pytest.approx(1.0)
    assert result["corrupt_accuracy"] == pytest.approx(0.0)
    assert result["first_copy_accuracy"] == pytest.approx(0.0)
    assert result["copying_advantage"] == pytest.approx(1.0)
    assert result["n_sentences"] == 4
    assert len(result["records"]) == 4
    for index, record in enumerate(result["records"]):
        assert set(record) == {
            "index",
            "length",
            "clean_accuracy",
            "corrupt_accuracy",
            "first_copy_accuracy",
            "advantage",
        }
        assert record["index"] == index
        assert record["length"] == 4
        assert record["clean_accuracy"] == pytest.approx(1.0)
        assert record["corrupt_accuracy"] == pytest.approx(0.0)
        assert record["first_copy_accuracy"] == pytest.approx(0.0)
        assert record["advantage"] == pytest.approx(1.0)
    for key, estimate in (
        ("clean_ci", 1.0),
        ("corrupt_ci", 0.0),
        ("advantage_ci", 1.0),
    ):
        ci = result[key]
        assert set(ci) == {
            "estimate",
            "low",
            "high",
            "confidence",
            "n",
            "n_resamples",
        }
        assert ci["estimate"] == pytest.approx(estimate)
        assert ci["low"] <= ci["estimate"] <= ci["high"]
        assert ci["n"] == 4
        assert ci["confidence"] == pytest.approx(0.95)
        assert ci["n_resamples"] == 2000


def test_evaluate_copying_tiny_gpt_batch_size_and_determinism():
    model = _tiny_model(seed=3)
    task = _task_from_sentences(
        [[1, 2, 3, 4], [5, 6, 7, 8, 9], [10, 11, 12, 13, 14, 15]]
    )
    first = evaluate_copying(model, task, "cpu", batch_size=1)
    second = evaluate_copying(model, task, "cpu", batch_size=64)
    assert first == second
    assert first["n_sentences"] == 3
    assert len(first["records"]) == 3
    assert [record["length"] for record in first["records"]] == [4, 5, 6]
    for key in ("clean_accuracy", "corrupt_accuracy", "first_copy_accuracy"):
        assert 0.0 <= first[key] <= 1.0
    assert first["copying_advantage"] == pytest.approx(
        first["clean_accuracy"] - first["corrupt_accuracy"]
    )
    assert first["clean_ci"]["estimate"] == pytest.approx(
        first["clean_accuracy"]
    )
    assert first["corrupt_ci"]["estimate"] == pytest.approx(
        first["corrupt_accuracy"]
    )
    assert first["advantage_ci"]["estimate"] == pytest.approx(
        first["copying_advantage"]
    )
    assert first["clean_accuracy"] == pytest.approx(
        sum(record["clean_accuracy"] for record in first["records"]) / 3
    )
    assert first["corrupt_accuracy"] == pytest.approx(
        sum(record["corrupt_accuracy"] for record in first["records"]) / 3
    )
    for record in first["records"]:
        assert record["advantage"] == pytest.approx(
            record["clean_accuracy"] - record["corrupt_accuracy"]
        )


def test_evaluate_copying_handles_length_one_sentence():
    task = _task_from_sentences([[1], [2, 3]])
    model = _OffsetCopyModel(vocab_size=32, offset=0)
    result = evaluate_copying(model, task, torch.device("cpu"))
    assert result["clean_accuracy"] == pytest.approx(0.5)
    assert result["corrupt_accuracy"] == pytest.approx(0.0)
    assert result["first_copy_accuracy"] == pytest.approx(0.0)
    assert result["copying_advantage"] == pytest.approx(0.5)
    assert result["records"][0]["length"] == 1
    assert result["records"][0]["first_copy_accuracy"] == pytest.approx(0.0)
    assert result["records"][0]["clean_accuracy"] == pytest.approx(1.0)


def test_evaluate_copying_disables_dropout_and_validates():
    model = _tiny_model(seed=13, dropout=0.5)
    task = _task_from_sentences([[1, 2, 3, 4], [5, 6, 7, 8, 9]])
    first = evaluate_copying(model, task, "cpu")
    second = evaluate_copying(model, task, "cpu")
    assert first == second
    with pytest.raises(ValueError):
        evaluate_copying(model, task, "cpu", batch_size=0)
    with pytest.raises(ValueError):
        evaluate_copying(model, {"lengths": []}, "cpu")


def test_head_scores_uniform_attention_exact():
    model = _tiny_model(n_layer=2, n_head=2, n_embd=16, seed=0)
    with torch.no_grad():
        for block in model.blocks:
            block.attn.qkv.weight.zero_()
            block.attn.qkv.bias.zero_()
    task = _task_from_sentences([[1, 2, 3, 4], [5, 6, 7, 8, 9]])
    result = head_scores(model, task, "cpu", batch_size=2)
    expected = (
        1 / 5 + 1 / 6 + 1 / 7 + 1 / 6 + 1 / 7 + 1 / 8 + 1 / 9
    ) / 7
    assert result["n_positions"] == 7
    for key in ("prev_token", "induction", "copy"):
        matrix = result[key]
        assert len(matrix) == 2
        for row in matrix:
            assert len(row) == 2
            for value in row:
                assert value == pytest.approx(expected, rel=1e-5)
    for entry in result["top_induction"]:
        assert entry["score"] == pytest.approx(expected, rel=1e-5)
    for entry in result["top_prev_token"]:
        assert entry["score"] == pytest.approx(expected, rel=1e-5)


def test_head_scores_shapes_ranges_and_determinism():
    model = _tiny_model(n_layer=2, n_head=2, n_embd=16, seed=1)
    task = _task_from_sentences(
        [[1, 2, 3, 4], [5, 6, 7, 8, 9], [10, 11, 12, 13, 14, 15]]
    )
    first = head_scores(model, task, "cpu", batch_size=2)
    second = head_scores(model, task, "cpu", batch_size=2)
    batched = head_scores(model, task, "cpu", batch_size=64)
    assert set(first) == {
        "prev_token",
        "induction",
        "copy",
        "top_induction",
        "top_prev_token",
        "n_positions",
    }
    assert first["n_positions"] == (4 - 1) + (5 - 1) + (6 - 1)
    for key in ("prev_token", "induction", "copy"):
        matrix = first[key]
        assert len(matrix) == 2
        for row in matrix:
            assert len(row) == 2
            for value in row:
                assert isinstance(value, float)
                assert 0.0 <= value <= 1.0
        for layer in range(2):
            for head in range(2):
                assert matrix[layer][head] == pytest.approx(
                    batched[key][layer][head], abs=1e-5
                )
    for key, matrix_key in (
        ("top_induction", "induction"),
        ("top_prev_token", "prev_token"),
    ):
        entries = first[key]
        assert len(entries) == 4
        scores = [entry["score"] for entry in entries]
        assert scores == sorted(scores, reverse=True)
        assert {
            (entry["layer"], entry["head"]) for entry in entries
        } == {(0, 0), (0, 1), (1, 0), (1, 1)}
        for entry in entries:
            assert set(entry) == {"layer", "head", "score"}
            assert entry["score"] == pytest.approx(
                first[matrix_key][entry["layer"]][entry["head"]]
            )
    assert first == second


def test_head_scores_disables_dropout():
    model = _tiny_model(seed=14, dropout=0.5)
    task = _task_from_sentences([[1, 2, 3, 4], [5, 6, 7, 8, 9]])
    first = head_scores(model, task, "cpu")
    second = head_scores(model, task, "cpu")
    assert first == second


def test_forward_with_attention_matches_model_logits():
    model = _tiny_model(seed=2)
    idx = torch.tensor(
        [[1, 2, 3, 4, 1, 2, 3], [5, 6, 7, 8, 9, 5, 6]], dtype=torch.long
    )
    model.eval()
    with torch.no_grad():
        attention, logits = _forward_with_attention(model, idx)
        reference, _ = model(idx)
    assert torch.allclose(logits, reference, atol=1e-5)
    assert set(attention) == {0, 1}
    upper = torch.triu(torch.ones(7, 7, dtype=torch.bool), diagonal=1)
    for layer_attention in attention.values():
        assert layer_attention.shape == (2, 2, 7, 7)
        assert torch.allclose(
            layer_attention.sum(dim=-1),
            torch.ones(2, 2, 7),
            atol=1e-5,
        )
        assert torch.all(layer_attention[..., upper] == 0)
    subset, subset_logits = _forward_with_attention(model, idx, layers={1})
    assert set(subset) == {1}
    assert torch.allclose(subset_logits, reference, atol=1e-5)
    assert torch.allclose(subset[1], attention[1])


def test_head_scores_matches_attention_patterns():
    model = _tiny_model(seed=4)
    task = _task_from_sentences([[1, 2, 3, 4], [5, 6, 7, 8, 9]])
    scores = head_scores(model, task, "cpu")
    heads = [(layer, head) for layer in range(2) for head in range(2)]
    patterns = attention_patterns(model, task, "cpu", heads, max_sentences=2)
    n_positions = 0
    sums = {
        (layer, head): {"prev_token": 0.0, "induction": 0.0, "copy": 0.0}
        for layer, head in heads
    }
    seq_len = task["clean"].shape[1] - 1
    for row, length in enumerate(task["lengths"]):
        tokens = task["clean"][row].tolist()
        for query in range(length, min(2 * length - 1, seq_len)):
            n_positions += 1
            first_occurrence = next(
                j for j in range(length) if tokens[j] == tokens[query]
            )
            for entry in patterns["heads"]:
                matrix = entry["patterns"][row]
                key = (entry["layer"], entry["head"])
                sums[key]["prev_token"] += matrix[query][query - 1]
                sums[key]["copy"] += matrix[query][query - length]
                if first_occurrence + 1 < query:
                    sums[key]["induction"] += matrix[query][first_occurrence + 1]
    assert n_positions == scores["n_positions"]
    for layer, head in heads:
        for name in ("prev_token", "induction", "copy"):
            expected = sums[(layer, head)][name] / n_positions
            assert scores[name][layer][head] == pytest.approx(
                expected, abs=1e-6
            )


def test_head_scores_rejects_sequence_longer_than_block_size():
    model = _tiny_model(block_size=8, seed=9)
    task = _task_from_sentences([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
    with pytest.raises(ValueError):
        head_scores(model, task, "cpu")
    with pytest.raises(ValueError):
        attention_patterns(model, task, "cpu", [(0, 0)])


def test_attention_patterns_shapes_and_contents():
    model = _tiny_model(seed=6)
    task = _task_from_sentences(
        [[1, 2, 3, 4], [5, 6, 7, 8, 9], [10, 11, 12, 13, 14, 15]]
    )
    heads = [(0, 0), (1, 1)]
    first = attention_patterns(model, task, "cpu", heads, max_sentences=2)
    second = attention_patterns(model, task, "cpu", heads, max_sentences=2)
    assert first == second
    assert set(first) == {"heads", "tokens", "lengths", "max_len"}
    assert first["max_len"] == 6
    assert first["lengths"] == [4, 5]
    seq_len = 2 * 6 - 1
    assert len(first["tokens"]) == 2
    for row in range(2):
        assert first["tokens"][row] == task["clean"][row, :-1].tolist()
        assert len(first["tokens"][row]) == seq_len
    assert len(first["heads"]) == 2
    for entry, (layer, head) in zip(first["heads"], heads):
        assert set(entry) == {"layer", "head", "patterns"}
        assert entry["layer"] == layer
        assert entry["head"] == head
        assert len(entry["patterns"]) == 2
        for pattern in entry["patterns"]:
            assert len(pattern) == seq_len
            for i, row_values in enumerate(pattern):
                assert len(row_values) == seq_len
                assert sum(row_values) == pytest.approx(1.0, abs=1e-5)
                for j, value in enumerate(row_values):
                    assert 0.0 <= value <= 1.0
                    if j > i:
                        assert value == 0.0


def test_attention_patterns_max_sentences_and_empty_heads():
    model = _tiny_model(seed=7)
    task = _task_from_sentences([[1, 2, 3, 4], [5, 6, 7, 8, 9]])
    one = attention_patterns(model, task, "cpu", [(0, 0)], max_sentences=1)
    assert len(one["heads"][0]["patterns"]) == 1
    assert one["lengths"] == [4]
    assert len(one["tokens"]) == 1
    many = attention_patterns(model, task, "cpu", [(0, 0)], max_sentences=10)
    assert len(many["heads"][0]["patterns"]) == 2
    assert many["lengths"] == [4, 5]
    empty = attention_patterns(model, task, "cpu", [], max_sentences=2)
    assert empty["heads"] == []
    assert empty["lengths"] == [4, 5]
    assert len(empty["tokens"]) == 2
    assert empty["max_len"] == 5


def test_attention_patterns_validation():
    model = _tiny_model(seed=8)
    task = _task_from_sentences([[1, 2, 3, 4], [5, 6, 7, 8, 9]])
    with pytest.raises(ValueError):
        attention_patterns(model, task, "cpu", [(2, 0)])
    with pytest.raises(ValueError):
        attention_patterns(model, task, "cpu", [(0, 2)])
    with pytest.raises(ValueError):
        attention_patterns(model, task, "cpu", [(-1, 0)])
    with pytest.raises(ValueError):
        attention_patterns(model, task, "cpu", [(0, 0)], max_sentences=0)


def test_attention_patterns_disables_dropout():
    model = _tiny_model(seed=15, dropout=0.5)
    task = _task_from_sentences([[1, 2, 3, 4], [5, 6, 7, 8, 9]])
    first = attention_patterns(model, task, "cpu", [(0, 0)])
    second = attention_patterns(model, task, "cpu", [(0, 0)])
    assert first == second


def test_end_to_end_copy_task_with_tiny_model(tmp_path):
    docs = [
        "One two three four. Five six seven eight. "
        "Nine ten eleven twelve.",
        "Red blue green cat. Dog bird fish sun. "
        "Moon star alpha beta.",
    ]
    path = _write_text(tmp_path, docs)
    tokenizer = _WordTokenizer(_WORDS)
    task = build_copy_task(
        path, tokenizer, n_sentences=4, min_tokens=4, max_tokens=4, seed=11
    )
    assert task["max_len"] == 4
    model = _tiny_model(seed=12)
    result = evaluate_copying(model, task, "cpu")
    assert result["n_sentences"] == 4
    assert 0.0 <= result["clean_accuracy"] <= 1.0
    assert 0.0 <= result["corrupt_accuracy"] <= 1.0
    scores = head_scores(model, task, "cpu")
    assert scores["n_positions"] == 4 * (4 - 1)
    patterns = attention_patterns(model, task, "cpu", [(0, 0)], max_sentences=4)
    seq_len = 2 * 4 - 1
    assert len(patterns["heads"][0]["patterns"]) == 4
    assert len(patterns["heads"][0]["patterns"][0]) == seq_len
