from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from tiny_llm.config import ModelConfig
from tiny_llm.finetune import (
    batched_greedy_generate,
    build_parser,
    evaluate_task,
    main,
    run_finetune,
)
from tiny_llm.generate import load_model
from tiny_llm.lora import apply_lora, load_lora
from tiny_llm.model import GPT
from tiny_llm.tasks import build_name_task
from tiny_llm.tokenizer import BPETokenizer

NAMES = ["Lily", "Tim", "Sam", "Mia", "Leo", "Ava", "Max", "Zoe", "Ben", "Ella"]
VERBS_TO = [
    "ran",
    "walked",
    "went",
    "skipped",
    "hopped",
    "flew",
    "crawled",
    "marched",
    "dashed",
    "strolled",
]
VERBS_IN = [
    "played",
    "sat",
    "stood",
    "smiled",
    "laughed",
    "slept",
    "read",
    "sang",
    "ate",
    "hid",
]
PLACES = [
    "park",
    "yard",
    "hill",
    "beach",
    "garden",
    "river",
    "road",
    "field",
    "woods",
    "lake",
]


def _story(i: int) -> str:
    name = NAMES[i % len(NAMES)]
    verb_idx = (i // len(NAMES)) % 10
    place = PLACES[(i // (len(NAMES) * 10)) % len(PLACES)]
    if verb_idx < len(VERBS_TO):
        return f"A child named {name} {VERBS_TO[verb_idx]} to the {place}."
    return (
        f"A child named {name} {VERBS_IN[verb_idx - len(VERBS_TO)]} "
        f"in the {place}."
    )


def _write_corpus(cleaned_dir: Path) -> tuple[str, str]:
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    train_text = "<|endoftext|>".join(_story(i) for i in range(50))
    val_text = "<|endoftext|>".join(_story(i) for i in range(50, 62))
    (cleaned_dir / "train.txt").write_text(train_text, encoding="utf-8")
    (cleaned_dir / "val.txt").write_text(val_text, encoding="utf-8")
    return train_text, val_text


def _build_tiny_assets(tmp_path: Path):
    cleaned_dir = tmp_path / "cleaned"
    train_text, val_text = _write_corpus(cleaned_dir)
    tokenizer = BPETokenizer.train(
        train_text + "<|endoftext|>" + val_text, vocab_size=320
    )
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=64,
        n_layer=1,
        n_head=2,
        n_embd=32,
        dropout=0.0,
        tie_weights=True,
    )
    torch.manual_seed(0)
    model = GPT(cfg)
    checkpoint_path = tmp_path / "base.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "model_config": asdict(cfg),
            "step": 0,
            "val_loss": 0.0,
            "train_config": {},
        },
        checkpoint_path,
    )
    return (
        cleaned_dir,
        tokenizer_path,
        checkpoint_path,
        tokenizer,
        train_text,
        val_text,
    )


class _NextTokenModel(nn.Module):
    """Predicts token (current + 1) % vocab at every position."""

    def __init__(self, vocab_size: int = 32, block_size: int = 16) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.cfg = ModelConfig(
            vocab_size=vocab_size,
            block_size=block_size,
            n_layer=1,
            n_head=1,
            n_embd=8,
        )
        self.calls = 0

    def forward(self, idx: torch.Tensor):
        self.calls += 1
        batch, length = idx.shape
        logits = torch.full(
            (batch, length, self.vocab_size), -10.0, device=idx.device
        )
        next_ids = (idx + 1) % self.vocab_size
        logits.scatter_(2, next_ids.unsqueeze(-1), 10.0)
        return logits, None


class _UniformModel(nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size

    def forward(self, idx: torch.Tensor):
        batch, length = idx.shape
        return torch.zeros(
            (batch, length, self.vocab_size), device=idx.device
        ), None


class _ConstantTokenModel(nn.Module):
    def __init__(self, vocab_size: int, token_id: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.token_id = token_id

    def forward(self, idx: torch.Tensor):
        batch, length = idx.shape
        logits = torch.full(
            (batch, length, self.vocab_size), -10.0, device=idx.device
        )
        logits[:, :, self.token_id] = 10.0
        return logits, None


def test_batched_greedy_generate_matches_individual():
    model = _NextTokenModel(vocab_size=32, block_size=16)
    prompts = [[1, 2, 3], [4, 5, 6, 7, 8], [9, 10]]
    batched = batched_greedy_generate(
        model,
        prompts,
        max_new_tokens=5,
        eos_id=None,
        block_size=16,
        device="cpu",
    )
    individual = [
        batched_greedy_generate(
            model,
            [prompt],
            max_new_tokens=5,
            eos_id=None,
            block_size=16,
            device="cpu",
        )[0]
        for prompt in prompts
    ]
    assert batched == individual
    assert batched == [
        [4, 5, 6, 7, 8],
        [9, 10, 11, 12, 13],
        [11, 12, 13, 14, 15],
    ]


def test_batched_greedy_generate_respects_eos():
    model = _NextTokenModel(vocab_size=32, block_size=16)
    generated = batched_greedy_generate(
        model,
        [[1, 2, 3], [10, 11]],
        max_new_tokens=5,
        eos_id=6,
        block_size=16,
        device="cpu",
    )
    assert generated == [[4, 5], [12, 13, 14, 15, 16]]

    immediate = batched_greedy_generate(
        model,
        [[1, 2, 3]],
        max_new_tokens=4,
        eos_id=4,
        block_size=16,
        device="cpu",
    )
    assert immediate == [[]]


def test_batched_greedy_generate_rejects_too_long_prompt():
    model = _NextTokenModel(vocab_size=32, block_size=16)
    with pytest.raises(ValueError):
        batched_greedy_generate(
            model,
            [[1] * 10],
            max_new_tokens=4,
            block_size=12,
            device="cpu",
        )
    generated = batched_greedy_generate(
        model,
        [[1] * 8],
        max_new_tokens=4,
        block_size=12,
        device="cpu",
    )
    assert generated == [[2, 3, 4, 5]]


def test_batched_greedy_generate_uses_one_forward_per_token():
    model = _NextTokenModel(vocab_size=32, block_size=16)
    generated = batched_greedy_generate(
        model,
        [[1, 2, 3], [4, 5, 6, 7], [8, 9]],
        max_new_tokens=4,
        eos_id=None,
        block_size=16,
        device="cpu",
    )
    assert len(generated) == 3
    assert model.calls == 4


def test_batched_greedy_generate_edge_cases():
    model = _NextTokenModel(vocab_size=32, block_size=16)
    assert (
        batched_greedy_generate(model, [], max_new_tokens=4, block_size=16)
        == []
    )
    assert batched_greedy_generate(
        model, [[1, 2]], max_new_tokens=0, block_size=16
    ) == [[]]


def test_evaluate_task_uniform_model():
    tokenizer = BPETokenizer()
    vocab_size = tokenizer.vocab_size
    model = _UniformModel(vocab_size)
    examples = [
        {
            "prompt": "a",
            "answer": "b",
            "prompt_ids": [97],
            "target_ids": [98, 99],
            "input_ids": [97, 98, 99],
            "labels": [-100, 98, 99],
        },
        {
            "prompt": "c",
            "answer": "d",
            "prompt_ids": [99, 100],
            "target_ids": [101],
            "input_ids": [99, 100, 101],
            "labels": [-100, -100, 101],
        },
        {
            "prompt": "e",
            "answer": "f",
            "prompt_ids": [102],
            "target_ids": [103, 104],
            "input_ids": [102, 103, 104],
            "labels": [-100, 103, 104],
        },
    ]
    result = evaluate_task(
        model,
        tokenizer,
        examples,
        block_size=16,
        device="cpu",
        max_new_tokens=2,
        batch_size=2,
    )
    assert result["predictions"] == ["\x00\x00", "\x00\x00", "\x00\x00"]
    assert result["accuracy"] == 0.0
    assert result["target_loss"] == pytest.approx(math.log(vocab_size))
    assert result["target_perplexity"] == pytest.approx(vocab_size)


def test_evaluate_task_accuracy_case_insensitive():
    tokenizer = BPETokenizer()
    model = _ConstantTokenModel(tokenizer.vocab_size, 98)
    examples = [
        {
            "prompt": "a",
            "answer": "b",
            "prompt_ids": [97],
            "target_ids": [98],
            "input_ids": [97, 98],
            "labels": [-100, 98],
        },
        {
            "prompt": "a",
            "answer": "B",
            "prompt_ids": [97],
            "target_ids": [98],
            "input_ids": [97, 98],
            "labels": [-100, 98],
        },
    ]
    result = evaluate_task(
        model,
        tokenizer,
        examples,
        block_size=16,
        device="cpu",
        max_new_tokens=1,
        batch_size=2,
    )
    assert result["predictions"] == ["b", "b"]
    assert result["accuracy"] == 1.0


def test_run_finetune_end_to_end(tmp_path):
    (
        cleaned_dir,
        tokenizer_path,
        checkpoint_path,
        tokenizer,
        train_text,
        val_text,
    ) = _build_tiny_assets(tmp_path)
    out_dir = tmp_path / "checkpoints" / "lora"
    results_path = tmp_path / "reports" / "phase3_lora_results.json"

    results = run_finetune(
        base_checkpoint=str(checkpoint_path),
        tokenizer_path=str(tokenizer_path),
        cleaned_dir=str(cleaned_dir),
        out_dir=str(out_dir),
        results_path=str(results_path),
        steps=4,
        batch_size=4,
        eval_interval=2,
        max_train=24,
        max_eval=12,
        max_new_tokens=4,
        lr=1e-2,
        device="cpu",
    )

    assert results_path.exists()
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert set(payload) == {
        "config",
        "task",
        "model",
        "baseline",
        "lora",
        "comparison",
        "curve",
        "samples",
    }
    assert set(payload["config"]) == {
        "base_checkpoint",
        "tokenizer",
        "cleaned_dir",
        "lora_r",
        "lora_alpha",
        "lora_dropout",
        "target_modules",
        "lr",
        "weight_decay",
        "steps",
        "batch_size",
        "eval_interval",
        "seed",
        "max_new_tokens",
        "device",
    }
    assert set(payload["task"]) == {
        "name",
        "question",
        "n_train",
        "n_eval",
        "avg_prompt_tokens",
        "avg_target_tokens",
        "unique_train_names",
        "unique_eval_names",
        "majority_name",
        "majority_baseline_accuracy",
    }
    assert set(payload["model"]) == {
        "total_params",
        "trainable_params",
        "trainable_fraction",
    }
    assert set(payload["baseline"]) == {
        "accuracy",
        "target_loss",
        "target_perplexity",
    }
    assert set(payload["lora"]) == {
        "best_step",
        "accuracy",
        "target_loss",
        "target_perplexity",
    }
    assert set(payload["comparison"]) == {
        "accuracy_delta",
        "accuracy_gain_pct_points",
        "loss_delta",
        "perplexity_ratio",
    }
    for point in payload["curve"]:
        assert set(point) == {
            "step",
            "eval_accuracy",
            "eval_loss",
            "train_loss",
        }
    for sample in payload["samples"]:
        assert set(sample) == {
            "prompt",
            "gold",
            "baseline_prediction",
            "lora_prediction",
            "baseline_correct",
            "lora_correct",
        }

    assert payload["config"]["steps"] == 4
    assert payload["config"]["batch_size"] == 4
    assert payload["config"]["eval_interval"] == 2
    assert payload["config"]["lora_r"] == 8
    assert payload["config"]["lora_alpha"] == 16.0
    assert payload["config"]["target_modules"] == ["qkv", "proj", "fc"]
    assert payload["config"]["device"] == "cpu"
    assert payload["task"]["name"] == "name_extraction"
    assert payload["task"]["n_train"] == 24
    assert payload["task"]["n_eval"] == 12
    assert payload["task"]["unique_train_names"] > 0
    assert payload["task"]["unique_eval_names"] > 0
    assert payload["task"]["majority_name"]
    assert 0.0 <= payload["task"]["majority_baseline_accuracy"] <= 1.0
    assert payload["lora"]["best_step"] in (2, 4)

    curve = payload["curve"]
    assert curve[0]["step"] == 0
    assert curve[0]["train_loss"] is None
    assert [point["step"] for point in curve] == [0, 2, 4]
    for point in curve[1:]:
        assert point["train_loss"] is not None
        assert math.isfinite(point["train_loss"])
        assert point["train_loss"] > 0

    for section in ("baseline", "lora"):
        assert 0.0 <= payload[section]["accuracy"] <= 1.0
        assert math.isfinite(payload[section]["target_loss"])
        assert payload[section]["target_loss"] > 0
        assert payload[section]["target_perplexity"] == pytest.approx(
            math.exp(payload[section]["target_loss"])
        )
    assert 0.0 <= payload["model"]["trainable_fraction"] < 1.0
    assert payload["model"]["trainable_params"] > 0
    assert (
        payload["model"]["total_params"]
        > payload["model"]["trainable_params"]
    )

    baseline = payload["baseline"]
    lora = payload["lora"]
    comparison = payload["comparison"]
    assert comparison["accuracy_delta"] == pytest.approx(
        lora["accuracy"] - baseline["accuracy"]
    )
    assert comparison["accuracy_gain_pct_points"] == pytest.approx(
        100.0 * (lora["accuracy"] - baseline["accuracy"])
    )
    assert comparison["loss_delta"] == pytest.approx(
        baseline["target_loss"] - lora["target_loss"]
    )
    assert comparison["perplexity_ratio"] == pytest.approx(
        baseline["target_perplexity"] / lora["target_perplexity"]
    )

    adapter_path = out_dir / "adapter.pt"
    assert adapter_path.exists()
    fresh_model, _ = load_model(checkpoint_path, torch.device("cpu"))
    apply_lora(
        fresh_model,
        r=payload["config"]["lora_r"],
        alpha=payload["config"]["lora_alpha"],
        dropout=payload["config"]["lora_dropout"],
        target_modules=tuple(payload["config"]["target_modules"]),
    )
    adapter_config = load_lora(fresh_model, adapter_path)
    assert adapter_config["step"] == lora["best_step"]
    assert adapter_config["r"] == payload["config"]["lora_r"]
    task = build_name_task(
        train_text,
        val_text,
        tokenizer,
        block_size=fresh_model.cfg.block_size,
        max_train=24,
        max_eval=12,
        seed=1337,
    )
    reloaded = evaluate_task(
        fresh_model,
        tokenizer,
        task["eval"],
        fresh_model.cfg.block_size,
        torch.device("cpu"),
        max_new_tokens=4,
    )
    assert reloaded["accuracy"] == pytest.approx(lora["accuracy"])
    assert reloaded["target_loss"] == pytest.approx(lora["target_loss"])

    samples = payload["samples"]
    assert 0 < len(samples) <= 8
    for sample in samples:
        assert isinstance(sample["prompt"], str)
        assert len(sample["prompt"]) <= 200
        assert isinstance(sample["gold"], str)
        assert isinstance(sample["baseline_prediction"], str)
        assert isinstance(sample["lora_prediction"], str)
        assert sample["baseline_correct"] == (
            sample["baseline_prediction"].lower()
            == sample["gold"].lower()
        )
        assert sample["lora_correct"] == (
            sample["lora_prediction"].lower() == sample["gold"].lower()
        )


def test_run_finetune_missing_files(tmp_path):
    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError, match="train.txt") as excinfo:
        run_finetune(cleaned_dir=str(missing), device="cpu")
    assert "tiny_llm.clean" in str(excinfo.value)

    cleaned_dir = tmp_path / "cleaned"
    cleaned_dir.mkdir()
    (cleaned_dir / "train.txt").write_text("hello", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="val.txt") as excinfo:
        run_finetune(cleaned_dir=str(cleaned_dir), device="cpu")
    assert "tiny_llm.clean" in str(excinfo.value)

    (cleaned_dir / "val.txt").write_text("world", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="tokenizer") as excinfo:
        run_finetune(
            cleaned_dir=str(cleaned_dir),
            tokenizer_path=str(tmp_path / "missing_tokenizer.json"),
            device="cpu",
        )
    assert "missing_tokenizer.json" in str(excinfo.value)


def test_main_reports_missing_files(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        main(["--cleaned-dir", str(tmp_path / "missing"), "--device", "cpu"])
    assert "tiny_llm.clean" in str(excinfo.value)


def test_build_parser_defaults():
    args = build_parser().parse_args([])
    assert args.base_checkpoint == "checkpoints/phase2/clean/best.pt"
    assert args.tokenizer == "data/phase2/tokenizer.json"
    assert args.cleaned_dir == "data/cleaned"
    assert args.out_dir == "checkpoints/phase3/lora"
    assert args.results == "reports/phase3_lora_results.json"
    assert args.lora_r == 8
    assert args.lora_alpha == 16.0
    assert args.lora_dropout == 0.0
    assert args.lr == 1e-3
    assert args.weight_decay == 0.0
    assert args.steps == 600
    assert args.batch_size == 16
    assert args.eval_interval == 100
    assert args.max_train == 4000
    assert args.max_eval == 1000
    assert args.max_new_tokens == 8
    assert args.seed == 1337
    assert args.device == "auto"
