from __future__ import annotations

import json
import math

import pytest
import torch
import torch.nn.functional as F

from tiny_llm.ablation import (
    ablate_heads,
    evaluate_with_ablation,
    run_ablation_experiment,
)
from tiny_llm.circuits import build_copy_task, evaluate_copying
from tiny_llm.config import ModelConfig
from tiny_llm.model import GPT


def _tiny_model(
    n_layer: int = 2,
    n_head: int = 2,
    n_embd: int = 16,
    vocab_size: int = 32,
    block_size: int = 16,
    seed: int = 0,
) -> GPT:
    cfg = ModelConfig(
        vocab_size=vocab_size,
        block_size=block_size,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        dropout=0.0,
        tie_weights=True,
    )
    torch.manual_seed(seed)
    model = GPT(cfg)
    model.eval()
    return model


def _tiny_task() -> dict:
    sentences = [
        [1, 2, 3],
        [4, 5, 6, 7],
        [8, 9, 10, 11, 12],
        [13, 14, 15],
    ]
    lengths = [len(sentence) for sentence in sentences]
    max_len = max(lengths)
    n_sentences = len(sentences)
    clean = torch.zeros((n_sentences, 2 * max_len), dtype=torch.long)
    corrupt = torch.zeros((n_sentences, 2 * max_len), dtype=torch.long)
    for index, sentence in enumerate(sentences):
        length = lengths[index]
        sentence_tensor = torch.tensor(sentence, dtype=torch.long)
        clean[index, :length] = sentence_tensor
        clean[index, length : 2 * length] = sentence_tensor
        next_sentence = sentences[(index + 1) % n_sentences]
        first_copy = (
            next_sentence * (length // len(next_sentence) + 1)
        )[:length]
        corrupt[index, :length] = torch.tensor(first_copy, dtype=torch.long)
        corrupt[index, length : 2 * length] = sentence_tensor
    return {
        "sentences": sentences,
        "clean": clean,
        "corrupt": corrupt,
        "lengths": lengths,
        "max_len": max_len,
        "n_sentences": n_sentences,
    }


def _previous_token_model() -> GPT:
    """Build a hand-crafted 2-head model whose head 0 copies the previous token."""
    cfg = ModelConfig(
        vocab_size=16,
        block_size=16,
        n_layer=1,
        n_head=2,
        n_embd=64,
        dropout=0.0,
        tie_weights=False,
    )
    torch.manual_seed(0)
    model = GPT(cfg)
    with torch.no_grad():
        model.token_embedding.weight.zero_()
        for token in range(16):
            model.token_embedding.weight[token, token] = 1.0
        model.position_embedding.weight.zero_()
        for position in range(16):
            model.position_embedding.weight[position, 16 + position] = 1.0
        attn = model.blocks[0].attn
        attn.qkv.weight.zero_()
        attn.qkv.bias.zero_()
        for position in range(16):
            attn.qkv.weight[16 + position, 16 + position] = 3.0
        for position in range(15):
            attn.qkv.weight[64 + 16 + position + 1, 16 + position] = 1.0
        for token in range(16):
            attn.qkv.weight[128 + token, token] = 1.0
        attn.proj.weight.zero_()
        attn.proj.bias.zero_()
        for token in range(16):
            attn.proj.weight[token, token] = 2.0
        mlp = model.blocks[0].mlp
        mlp.fc.weight.zero_()
        mlp.fc.bias.zero_()
        mlp.proj.weight.zero_()
        mlp.proj.bias.zero_()
        model.lm_head.weight.zero_()
        for token in range(16):
            model.lm_head.weight[token, token] = 1.0
    model.eval()
    return model


def _period2_task() -> dict:
    sentences = [
        [1, 2, 1, 2, 1, 2],
        [3, 4, 3, 4, 3, 4],
        [5, 6, 5, 6, 5, 6],
        [7, 8, 7, 8, 7, 8],
    ]
    lengths = [len(sentence) for sentence in sentences]
    max_len = max(lengths)
    n_sentences = len(sentences)
    clean = torch.zeros((n_sentences, 2 * max_len), dtype=torch.long)
    corrupt = torch.zeros((n_sentences, 2 * max_len), dtype=torch.long)
    for index, sentence in enumerate(sentences):
        length = lengths[index]
        sentence_tensor = torch.tensor(sentence, dtype=torch.long)
        clean[index, :length] = sentence_tensor
        clean[index, length : 2 * length] = sentence_tensor
        next_sentence = sentences[(index + 1) % n_sentences]
        first_copy = (
            next_sentence * (length // len(next_sentence) + 1)
        )[:length]
        corrupt[index, :length] = torch.tensor(first_copy, dtype=torch.long)
        corrupt[index, length : 2 * length] = sentence_tensor
    return {
        "sentences": sentences,
        "clean": clean,
        "corrupt": corrupt,
        "lengths": lengths,
        "max_len": max_len,
        "n_sentences": n_sentences,
    }


def _manual_forward(
    model: GPT,
    idx: torch.Tensor,
    ablated=(),
    mode: str = "zero",
) -> torch.Tensor:
    batch, seq_len = idx.shape
    x = model.token_embedding(idx) + model.position_embedding(
        torch.arange(seq_len, device=idx.device)
    )
    for layer_index, block in enumerate(model.blocks):
        attn = block.attn
        hidden = block.ln1(x)
        q, k, v = attn.qkv(hidden).split(attn.n_embd, dim=2)
        q = q.view(batch, seq_len, attn.n_head, attn.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, attn.n_head, attn.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, attn.n_head, attn.head_dim).transpose(1, 2)
        weights = (q @ k.transpose(-2, -1)) / math.sqrt(attn.head_dim)
        weights = weights.masked_fill(
            ~attn.causal_mask[:seq_len, :seq_len], float("-inf")
        )
        weights = F.softmax(weights, dim=-1)
        y = weights @ v
        for layer, head in ablated:
            if layer != layer_index:
                continue
            if mode == "zero":
                y[:, head, :, :] = 0.0
            else:
                y[:, head, :, :] = y[:, head, :, :].mean(dim=1, keepdim=True)
        y = y.transpose(1, 2).contiguous().view(batch, seq_len, attn.n_embd)
        x = x + attn.proj(y)
        x = x + block.mlp(block.ln2(x))
    return model.lm_head(model.ln_f(x))


class _WordTokenizer:
    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}

    def encode(self, text: str) -> list[int]:
        ids = []
        for word in text.split():
            word = word.strip(".!?")
            if word not in self.vocab:
                self.vocab[word] = len(self.vocab) + 1
            ids.append(self.vocab[word])
        return ids


def test_ablate_heads_zero_changes_logits_and_restores():
    model = _tiny_model()
    idx = torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]])
    with torch.no_grad():
        baseline, _ = model(idx)
    with ablate_heads(model, [(0, 0)], mode="zero"):
        assert "forward" in model.blocks[0].attn.__dict__
        with torch.no_grad():
            ablated, _ = model(idx)
    assert not torch.allclose(ablated, baseline)
    assert torch.allclose(
        ablated, _manual_forward(model, idx, [(0, 0)], "zero"), atol=1e-6
    )
    assert "forward" not in model.blocks[0].attn.__dict__
    with torch.no_grad():
        restored, _ = model(idx)
    assert torch.equal(restored, baseline)


def test_ablate_heads_mean_mode_and_nested_restore():
    model = _tiny_model()
    idx = torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]])
    with torch.no_grad():
        baseline, _ = model(idx)
    with ablate_heads(model, [(1, 1)], mode="mean"):
        with torch.no_grad():
            mean_logits, _ = model(idx)
        with ablate_heads(model, [(1, 1)], mode="zero"):
            with torch.no_grad():
                zero_logits, _ = model(idx)
        with torch.no_grad():
            mean_again, _ = model(idx)
    assert not torch.allclose(mean_logits, baseline)
    assert not torch.allclose(mean_logits, zero_logits)
    assert torch.allclose(mean_logits, mean_again)
    assert torch.allclose(
        mean_logits, _manual_forward(model, idx, [(1, 1)], "mean"), atol=1e-6
    )
    assert torch.allclose(
        zero_logits, _manual_forward(model, idx, [(1, 1)], "zero"), atol=1e-6
    )
    assert "forward" not in model.blocks[1].attn.__dict__
    with torch.no_grad():
        restored, _ = model(idx)
    assert torch.equal(restored, baseline)


def test_ablate_heads_multiple_heads_same_layer():
    model = _tiny_model(n_layer=2, n_head=4, n_embd=16)
    idx = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
    with ablate_heads(model, [(0, 0), (0, 2)], mode="zero"):
        with torch.no_grad():
            both, _ = model(idx)
        with ablate_heads(model, [(0, 0)], mode="zero"):
            with torch.no_grad():
                only_one, _ = model(idx)
    assert not torch.allclose(both, only_one)
    assert torch.allclose(
        both,
        _manual_forward(model, idx, [(0, 0), (0, 2)], "zero"),
        atol=1e-6,
    )
    assert torch.allclose(
        only_one, _manual_forward(model, idx, [(0, 0)], "zero"), atol=1e-6
    )


def test_ablate_heads_multiple_layers():
    model = _tiny_model(n_layer=2, n_head=2, n_embd=16)
    idx = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
    with ablate_heads(model, [(0, 0), (1, 1)], mode="mean"):
        with torch.no_grad():
            ablated, _ = model(idx)
    assert torch.allclose(
        ablated,
        _manual_forward(model, idx, [(0, 0), (1, 1)], "mean"),
        atol=1e-6,
    )


def test_ablate_heads_all_heads_zero_removes_attention():
    model = _tiny_model(n_layer=1, n_head=2, n_embd=16)
    idx = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
    with ablate_heads(model, [(0, 0), (0, 1)], mode="zero"):
        with torch.no_grad():
            ablated, _ = model(idx)
    with torch.no_grad():
        batch, seq_len = idx.shape
        x = model.token_embedding(idx) + model.position_embedding(
            torch.arange(seq_len)
        )
        x = x + model.blocks[0].mlp(model.blocks[0].ln2(x))
        expected = model.lm_head(model.ln_f(x))
    assert torch.allclose(ablated, expected, atol=1e-6)


def test_ablate_heads_cache_raises():
    model = _tiny_model()
    x = torch.randn(2, 4, model.cfg.n_embd)
    with ablate_heads(model, [(0, 0)], mode="zero"):
        with pytest.raises(ValueError, match="KV cache"):
            model.blocks[0].attn(x, cache=object())
        with pytest.raises(ValueError, match="KV cache"):
            model.blocks[0].attn(
                x,
                cache=object(),
                layer_idx=0,
                positions=None,
                cache_step=None,
                update_length=False,
            )
    with torch.no_grad():
        out = model.blocks[0].attn(x)
    assert out.shape == x.shape


def test_ablate_heads_empty_is_noop():
    model = _tiny_model()
    idx = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        baseline, _ = model(idx)
    with ablate_heads(model, [], mode="zero"):
        assert "forward" not in model.blocks[0].attn.__dict__
        with torch.no_grad():
            same, _ = model(idx)
    assert torch.equal(same, baseline)


def test_ablate_heads_restores_after_exception():
    model = _tiny_model()
    idx = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        baseline, _ = model(idx)
    with pytest.raises(RuntimeError, match="boom"):
        with ablate_heads(model, [(0, 0), (1, 1)], mode="zero"):
            raise RuntimeError("boom")
    assert "forward" not in model.blocks[0].attn.__dict__
    assert "forward" not in model.blocks[1].attn.__dict__
    with torch.no_grad():
        restored, _ = model(idx)
    assert torch.equal(restored, baseline)


def test_ablate_heads_duplicate_heads():
    model = _tiny_model()
    idx = torch.tensor([[1, 2, 3, 4, 5]])
    with ablate_heads(model, [(0, 0)], mode="zero"):
        with torch.no_grad():
            once, _ = model(idx)
    with ablate_heads(model, [(0, 0), (0, 0)], mode="zero"):
        with torch.no_grad():
            twice, _ = model(idx)
    assert torch.equal(once, twice)


def test_ablate_heads_invalid_arguments():
    model = _tiny_model(n_layer=2, n_head=2)
    with pytest.raises(ValueError, match="mode"):
        with ablate_heads(model, [(0, 0)], mode="drop"):
            pass
    with pytest.raises(ValueError, match="layer"):
        with ablate_heads(model, [(2, 0)]):
            pass
    with pytest.raises(ValueError, match="head"):
        with ablate_heads(model, [(0, 2)]):
            pass
    with pytest.raises(ValueError, match="layer"):
        with ablate_heads(model, [(-1, 0)]):
            pass


def test_ablate_heads_gradients_flow():
    model = _tiny_model(n_layer=1, n_head=2, n_embd=16)
    model.train()
    idx = torch.tensor([[1, 2, 3, 4, 5]])
    with ablate_heads(model, [(0, 0)], mode="zero"):
        logits, _ = model(idx)
        loss = logits.pow(2).sum()
        loss.backward()
    assert model.token_embedding.weight.grad is not None
    assert model.blocks[0].attn.qkv.weight.grad is not None
    assert model.blocks[0].attn.proj.weight.grad is not None


def test_evaluate_with_ablation_keys_ranges_and_records():
    model = _tiny_model()
    task = _tiny_task()
    result = evaluate_with_ablation(
        model, task, "cpu", [], mode="zero", batch_size=2
    )
    assert set(result) == {
        "clean_accuracy",
        "corrupt_accuracy",
        "copying_advantage",
        "first_copy_accuracy",
        "n_sentences",
        "records",
    }
    for key in ("clean_accuracy", "corrupt_accuracy", "first_copy_accuracy"):
        assert 0.0 <= result[key] <= 1.0
    assert result["copying_advantage"] == pytest.approx(
        result["clean_accuracy"] - result["corrupt_accuracy"]
    )
    assert result["n_sentences"] == 4
    records = result["records"]
    assert len(records) == 4
    for index, record in enumerate(records):
        assert set(record) == {
            "index",
            "length",
            "clean_accuracy",
            "corrupt_accuracy",
            "advantage",
        }
        assert record["index"] == index
        assert record["length"] == task["lengths"][index]
        assert 0.0 <= record["clean_accuracy"] <= 1.0
        assert 0.0 <= record["corrupt_accuracy"] <= 1.0
        assert record["advantage"] == pytest.approx(
            record["clean_accuracy"] - record["corrupt_accuracy"]
        )
    assert result["clean_accuracy"] == pytest.approx(
        sum(record["clean_accuracy"] for record in records) / len(records)
    )
    assert result["corrupt_accuracy"] == pytest.approx(
        sum(record["corrupt_accuracy"] for record in records) / len(records)
    )
    assert result["copying_advantage"] == pytest.approx(
        sum(record["advantage"] for record in records) / len(records)
    )


def test_evaluate_with_ablation_matches_manual_metric():
    model = _tiny_model()
    task = _tiny_task()
    result = evaluate_with_ablation(model, task, "cpu", [], batch_size=64)
    clean = task["clean"]
    corrupt = task["corrupt"]
    lengths = task["lengths"]
    with torch.no_grad():
        clean_logits, _ = model(clean[:, :-1])
        corrupt_logits, _ = model(corrupt[:, :-1])
    clean_predictions = clean_logits.argmax(dim=-1)
    corrupt_predictions = corrupt_logits.argmax(dim=-1)
    expected_clean = []
    expected_corrupt = []
    expected_first = []
    for index, length in enumerate(lengths):
        targets = torch.arange(length, 2 * length)
        expected_clean.append(
            (
                clean_predictions[index, targets - 1] == clean[index, targets]
            )
            .float()
            .mean()
            .item()
        )
        expected_corrupt.append(
            (
                corrupt_predictions[index, targets - 1]
                == corrupt[index, targets]
            )
            .float()
            .mean()
            .item()
        )
        first_targets = torch.arange(1, length)
        expected_first.append(
            (
                clean_predictions[index, first_targets - 1]
                == clean[index, first_targets]
            )
            .float()
            .mean()
            .item()
        )
    assert result["clean_accuracy"] == pytest.approx(
        sum(expected_clean) / len(expected_clean)
    )
    assert result["corrupt_accuracy"] == pytest.approx(
        sum(expected_corrupt) / len(expected_corrupt)
    )
    assert result["first_copy_accuracy"] == pytest.approx(
        sum(expected_first) / len(expected_first)
    )
    for record, clean_acc, corrupt_acc in zip(
        result["records"], expected_clean, expected_corrupt
    ):
        assert record["clean_accuracy"] == pytest.approx(clean_acc)
        assert record["corrupt_accuracy"] == pytest.approx(corrupt_acc)


def test_evaluate_with_ablation_batch_size_invariance():
    model = _tiny_model()
    task = _tiny_task()
    full = evaluate_with_ablation(
        model, task, "cpu", [(0, 0)], batch_size=64
    )
    single = evaluate_with_ablation(
        model, task, "cpu", [(0, 0)], batch_size=1
    )
    assert full["clean_accuracy"] == pytest.approx(single["clean_accuracy"])
    assert full["corrupt_accuracy"] == pytest.approx(single["corrupt_accuracy"])
    assert full["first_copy_accuracy"] == pytest.approx(
        single["first_copy_accuracy"]
    )
    for full_record, single_record in zip(
        full["records"], single["records"]
    ):
        assert full_record["clean_accuracy"] == pytest.approx(
            single_record["clean_accuracy"]
        )
        assert full_record["corrupt_accuracy"] == pytest.approx(
            single_record["corrupt_accuracy"]
        )


def test_evaluate_with_ablation_changes_metrics():
    model = _previous_token_model()
    task = _period2_task()
    baseline = evaluate_with_ablation(model, task, "cpu", [])
    ablated = evaluate_with_ablation(
        model, task, "cpu", [(0, 0)], mode="zero"
    )
    assert baseline["clean_accuracy"] == pytest.approx(1.0)
    assert baseline["copying_advantage"] == pytest.approx(
        baseline["clean_accuracy"] - baseline["corrupt_accuracy"]
    )
    assert ablated["clean_accuracy"] == pytest.approx(0.0)
    assert ablated["copying_advantage"] == pytest.approx(0.0)
    assert ablated["clean_accuracy"] < baseline["clean_accuracy"]


def test_evaluate_with_ablation_mean_mode():
    model = _tiny_model()
    task = _tiny_task()
    result = evaluate_with_ablation(
        model, task, "cpu", [(0, 0)], mode="mean"
    )
    assert 0.0 <= result["clean_accuracy"] <= 1.0
    assert 0.0 <= result["corrupt_accuracy"] <= 1.0
    assert result["copying_advantage"] == pytest.approx(
        result["clean_accuracy"] - result["corrupt_accuracy"]
    )


def test_evaluate_with_ablation_accepts_list_inputs():
    model = _tiny_model()
    task = _tiny_task()
    tensor_result = evaluate_with_ablation(model, task, "cpu", [])
    list_task = {
        "clean": task["clean"].tolist(),
        "corrupt": task["corrupt"].tolist(),
        "lengths": task["lengths"],
    }
    list_result = evaluate_with_ablation(model, list_task, "cpu", [])
    assert list_result["clean_accuracy"] == pytest.approx(
        tensor_result["clean_accuracy"]
    )
    assert list_result["corrupt_accuracy"] == pytest.approx(
        tensor_result["corrupt_accuracy"]
    )
    assert list_result["first_copy_accuracy"] == pytest.approx(
        tensor_result["first_copy_accuracy"]
    )


def test_evaluate_with_ablation_zero_length_sentence():
    model = _tiny_model()
    task = _tiny_task()
    task["lengths"] = [0, 4, 5, 3]
    result = evaluate_with_ablation(model, task, "cpu", [])
    first = result["records"][0]
    assert first["clean_accuracy"] == 0.0
    assert first["corrupt_accuracy"] == 0.0
    assert first["advantage"] == 0.0


def test_evaluate_with_ablation_invalid_inputs():
    model = _tiny_model()
    task = _tiny_task()
    with pytest.raises(ValueError, match="batch_size"):
        evaluate_with_ablation(model, task, "cpu", [], batch_size=0)
    with pytest.raises(ValueError, match="missing required key"):
        evaluate_with_ablation(model, {"clean": task["clean"]}, "cpu", [])
    bad_shape = dict(task)
    bad_shape["corrupt"] = task["corrupt"][:, :-1]
    with pytest.raises(ValueError, match="same shape"):
        evaluate_with_ablation(model, bad_shape, "cpu", [])
    bad_lengths = dict(task)
    bad_lengths["lengths"] = [3, 4, 5, 6]
    with pytest.raises(ValueError, match="width"):
        evaluate_with_ablation(model, bad_lengths, "cpu", [])
    bad_count = dict(task)
    bad_count["lengths"] = [3, 4, 5]
    with pytest.raises(ValueError, match="lengths"):
        evaluate_with_ablation(model, bad_count, "cpu", [])


def test_evaluate_with_ablation_matches_circuits_evaluate_copying(tmp_path):
    text_path = tmp_path / "stories.txt"
    text_path.write_text(
        "a b c. d e f g. h i j k l. m n o.", encoding="utf-8"
    )
    tokenizer = _WordTokenizer()
    task = build_copy_task(
        text_path,
        tokenizer,
        n_sentences=4,
        min_tokens=2,
        max_tokens=8,
        seed=0,
    )
    model = _tiny_model()
    expected = evaluate_copying(model, task, "cpu", batch_size=2)
    result = evaluate_with_ablation(model, task, "cpu", [], batch_size=2)
    assert result["clean_accuracy"] == pytest.approx(
        expected["clean_accuracy"]
    )
    assert result["corrupt_accuracy"] == pytest.approx(
        expected["corrupt_accuracy"]
    )
    assert result["copying_advantage"] == pytest.approx(
        expected["copying_advantage"]
    )
    assert result["first_copy_accuracy"] == pytest.approx(
        expected["first_copy_accuracy"]
    )
    assert result["n_sentences"] == expected["n_sentences"]
    for record, expected_record in zip(
        result["records"], expected["records"]
    ):
        assert record["index"] == expected_record["index"]
        assert record["length"] == expected_record["length"]
        assert record["clean_accuracy"] == pytest.approx(
            expected_record["clean_accuracy"]
        )
        assert record["corrupt_accuracy"] == pytest.approx(
            expected_record["corrupt_accuracy"]
        )
        assert record["advantage"] == pytest.approx(
            expected_record["advantage"]
        )


def test_run_ablation_experiment_structure_and_deltas():
    model = _tiny_model(n_layer=2, n_head=4, n_embd=16)
    task = _tiny_task()
    candidate = [(0, 0), (1, 1)]
    control = [(0, 1), (1, 0)]
    result = run_ablation_experiment(
        model,
        task,
        "cpu",
        candidate,
        control_heads=control,
        seed=7,
        batch_size=2,
    )
    assert set(result) == {
        "baseline",
        "single",
        "combined",
        "n_sentences",
        "mode",
        "candidate_heads",
        "control_heads",
    }
    assert result["n_sentences"] == 4
    assert result["mode"] == "zero"
    assert result["candidate_heads"] == [[0, 0], [1, 1]]
    assert result["control_heads"] == [[0, 1], [1, 0]]
    baseline = result["baseline"]
    assert baseline["n_sentences"] == 4
    assert "records" in baseline
    assert "first_copy_accuracy" in baseline

    single = result["single"]
    assert [entry["name"] for entry in single] == [
        "L0H0",
        "L1H1",
        "L0H1",
        "L1H0",
    ]
    assert [entry["heads"] for entry in single] == [
        [[0, 0]],
        [[1, 1]],
        [[0, 1]],
        [[1, 0]],
    ]
    expected_keys = {
        "name",
        "heads",
        "clean_accuracy",
        "corrupt_accuracy",
        "copying_advantage",
        "delta_clean",
        "delta_advantage",
        "clean_ci",
        "advantage_ci",
    }
    for entry in single + result["combined"]:
        assert set(entry) == expected_keys
        assert entry["delta_clean"] == pytest.approx(
            entry["clean_accuracy"] - baseline["clean_accuracy"]
        )
        assert entry["delta_advantage"] == pytest.approx(
            entry["copying_advantage"] - baseline["copying_advantage"]
        )
        for ci_key in ("clean_ci", "advantage_ci"):
            ci = entry[ci_key]
            assert set(ci) == {
                "estimate",
                "low",
                "high",
                "confidence",
                "n",
                "n_resamples",
            }
            assert ci["n"] == 4
            assert ci["low"] <= ci["high"]
        assert entry["clean_ci"]["estimate"] == pytest.approx(
            entry["clean_accuracy"]
        )
        assert entry["advantage_ci"]["estimate"] == pytest.approx(
            entry["copying_advantage"]
        )

    combined = result["combined"]
    assert [entry["name"] for entry in combined] == [
        "candidate set",
        "control set",
        "all heads",
        "random set",
    ]
    by_name = {entry["name"]: entry for entry in combined}
    assert by_name["candidate set"]["heads"] == [[0, 0], [1, 1]]
    assert by_name["control set"]["heads"] == [[0, 1], [1, 0]]
    assert len(by_name["all heads"]["heads"]) == 8
    assert set(map(tuple, by_name["all heads"]["heads"])) == {
        (layer, head) for layer in range(2) for head in range(4)
    }
    random_heads = [tuple(pair) for pair in by_name["random set"]["heads"]]
    assert len(random_heads) == 2
    assert not (set(random_heads) & set(candidate))
    assert not (set(random_heads) & set(control))


def test_run_ablation_experiment_determinism():
    model = _tiny_model(n_layer=2, n_head=4, n_embd=16)
    task = _tiny_task()
    kwargs = {
        "candidate_heads": [(0, 0), (1, 1)],
        "control_heads": [(0, 1), (1, 0)],
        "seed": 123,
        "batch_size": 2,
    }
    first = run_ablation_experiment(model, task, "cpu", **kwargs)
    second = run_ablation_experiment(model, task, "cpu", **kwargs)
    assert json.dumps(first, sort_keys=True) == json.dumps(
        second, sort_keys=True
    )


def test_run_ablation_experiment_explicit_random_heads():
    model = _tiny_model(n_layer=2, n_head=4, n_embd=16)
    task = _tiny_task()
    result = run_ablation_experiment(
        model,
        task,
        "cpu",
        [(0, 0)],
        control_heads=[(0, 1)],
        random_heads=[(1, 2), (1, 3)],
        seed=5,
    )
    by_name = {entry["name"]: entry for entry in result["combined"]}
    assert by_name["random set"]["heads"] == [[1, 2], [1, 3]]


def test_run_ablation_experiment_no_control_heads():
    model = _tiny_model(n_layer=2, n_head=4, n_embd=16)
    task = _tiny_task()
    result = run_ablation_experiment(
        model, task, "cpu", [(0, 0), (1, 1)], seed=11
    )
    assert result["control_heads"] == []
    assert [entry["name"] for entry in result["combined"]] == [
        "candidate set",
        "all heads",
        "random set",
    ]
    assert [entry["name"] for entry in result["single"]] == ["L0H0", "L1H1"]
    random_heads = [
        tuple(pair) for pair in result["combined"][-1]["heads"]
    ]
    assert len(random_heads) == 2
    assert not (set(random_heads) & {(0, 0), (1, 1)})


def test_run_ablation_experiment_dedup_and_order():
    model = _tiny_model(n_layer=2, n_head=4, n_embd=16)
    task = _tiny_task()
    result = run_ablation_experiment(
        model,
        task,
        "cpu",
        candidate_heads=[(1, 1), (0, 0), (1, 1)],
        control_heads=[(0, 0), (0, 1), (0, 1)],
        seed=3,
    )
    assert result["candidate_heads"] == [[1, 1], [0, 0]]
    assert result["control_heads"] == [[0, 0], [0, 1]]
    assert [entry["name"] for entry in result["single"]] == [
        "L1H1",
        "L0H0",
        "L0H1",
    ]
    by_name = {entry["name"]: entry for entry in result["combined"]}
    assert by_name["candidate set"]["heads"] == [[1, 1], [0, 0]]
    assert by_name["control set"]["heads"] == [[0, 0], [0, 1]]


def test_run_ablation_experiment_random_pool_small():
    model = _tiny_model(n_layer=2, n_head=2, n_embd=16)
    task = _tiny_task()
    result = run_ablation_experiment(
        model,
        task,
        "cpu",
        candidate_heads=[(0, 0), (1, 1)],
        control_heads=[(0, 1), (1, 0)],
        seed=9,
    )
    by_name = {entry["name"]: entry for entry in result["combined"]}
    assert by_name["random set"]["heads"] == []
    assert by_name["random set"]["delta_clean"] == pytest.approx(0.0)
    assert by_name["random set"]["delta_advantage"] == pytest.approx(0.0)


def test_run_ablation_experiment_mean_mode():
    model = _tiny_model(n_layer=2, n_head=4, n_embd=16)
    task = _tiny_task()
    result = run_ablation_experiment(
        model,
        task,
        "cpu",
        [(0, 0)],
        control_heads=[(0, 1)],
        mode="mean",
        seed=4,
        batch_size=2,
    )
    assert result["mode"] == "mean"
    assert [entry["name"] for entry in result["single"]] == ["L0H0", "L0H1"]
    assert len(result["combined"]) == 4


def test_run_ablation_experiment_invalid_heads():
    model = _tiny_model(n_layer=2, n_head=4, n_embd=16)
    task = _tiny_task()
    with pytest.raises(ValueError, match="layer"):
        run_ablation_experiment(model, task, "cpu", [(2, 0)])
    with pytest.raises(ValueError, match="head"):
        run_ablation_experiment(model, task, "cpu", [(0, 4)])
    with pytest.raises(ValueError, match="head"):
        run_ablation_experiment(
            model, task, "cpu", [(0, 0)], control_heads=[(0, 4)]
        )
    with pytest.raises(ValueError, match="head"):
        run_ablation_experiment(
            model, task, "cpu", [(0, 0)], random_heads=[(0, 4)]
        )


def test_run_ablation_experiment_breaks_copying_behavior():
    model = _previous_token_model()
    task = _period2_task()
    result = run_ablation_experiment(
        model,
        task,
        "cpu",
        candidate_heads=[(0, 0)],
        control_heads=[(0, 1)],
        seed=1,
    )
    baseline = result["baseline"]
    assert baseline["clean_accuracy"] == pytest.approx(1.0)
    assert baseline["copying_advantage"] == pytest.approx(
        baseline["clean_accuracy"] - baseline["corrupt_accuracy"]
    )
    single = {entry["name"]: entry for entry in result["single"]}
    assert single["L0H0"]["clean_accuracy"] == pytest.approx(0.0)
    assert single["L0H0"]["delta_clean"] == pytest.approx(-1.0)
    assert single["L0H0"]["copying_advantage"] == pytest.approx(0.0)
    assert single["L0H1"]["clean_accuracy"] == pytest.approx(1.0)
    assert single["L0H1"]["delta_clean"] == pytest.approx(0.0)
    combined = {entry["name"]: entry for entry in result["combined"]}
    assert combined["candidate set"]["clean_accuracy"] == pytest.approx(0.0)
    assert combined["control set"]["clean_accuracy"] == pytest.approx(1.0)
    assert combined["all heads"]["clean_accuracy"] == pytest.approx(0.0)
    assert combined["random set"]["heads"] == []
    assert combined["random set"]["clean_accuracy"] == pytest.approx(1.0)
    assert combined["random set"]["delta_clean"] == pytest.approx(0.0)
