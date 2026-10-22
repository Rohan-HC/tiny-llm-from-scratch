from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from tiny_llm.experiment import build_parser, main, run_experiment
from tiny_llm.tokenizer import BPETokenizer

TINY_CONFIG = """\
[model]
vocab_size = 300
block_size = 16
n_layer = 1
n_head = 2
n_embd = 16
dropout = 0.0
tie_weights = true

[train]
batch_size = 4
max_steps = 2
eval_interval = 1
eval_iters = 1
warmup_steps = 1
log_interval = 1
device = "cpu"
dtype = "float32"
learning_rate = 1e-3
min_lr = 1e-4
weight_decay = 0.0
grad_clip = 1.0
seed = 7
"""


def _write_corpus(cleaned_dir: Path) -> None:
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    raw_docs: list[str] = []
    clean_docs: list[str] = []
    for i in range(300):
        sentence = (
            f"the quick brown fox number {i} jumps over the lazy dog "
            f"near the quiet river {i % 17}."
        )
        raw_docs.append(sentence)
        if i > 0 and i % 3 == 0:
            raw_docs.append(sentence)
        else:
            clean_docs.append(sentence)
    val_docs = [
        f"a lazy dog number {i} sleeps beside the quiet river {i % 13}."
        for i in range(60)
    ]
    (cleaned_dir / "train_raw.txt").write_text(
        "<|endoftext|>".join(raw_docs), encoding="utf-8"
    )
    (cleaned_dir / "train.txt").write_text(
        "<|endoftext|>".join(clean_docs), encoding="utf-8"
    )
    (cleaned_dir / "val.txt").write_text(
        "<|endoftext|>".join(val_docs), encoding="utf-8"
    )


def _write_config(tmp_path: Path) -> Path:
    config_path = tmp_path / "tiny.toml"
    config_path.write_text(TINY_CONFIG, encoding="utf-8")
    return config_path


def test_run_experiment_end_to_end(tmp_path):
    cleaned_dir = tmp_path / "cleaned"
    _write_corpus(cleaned_dir)
    config_path = _write_config(tmp_path)
    work_dir = tmp_path / "work"
    out_dir = tmp_path / "checkpoints"
    results_path = tmp_path / "reports" / "phase2_results.json"

    results = run_experiment(
        config_path=str(config_path),
        cleaned_dir=str(cleaned_dir),
        work_dir=str(work_dir),
        out_dir=str(out_dir),
        results_path=str(results_path),
        max_steps=2,
        device="cpu",
        eval_batches=2,
    )

    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == results
    assert set(loaded) == {"config", "tokenizer", "runs", "comparison"}

    config = loaded["config"]
    assert set(config) == {"config_path", "model", "train"}
    assert config["config_path"] == str(config_path)
    assert config["model"]["vocab_size"] == loaded["tokenizer"]["vocab_size"]
    assert config["model"]["block_size"] == 16
    assert config["model"]["n_layer"] == 1
    assert config["model"]["n_head"] == 2
    assert config["model"]["n_embd"] == 16
    assert config["model"]["dropout"] == 0.0
    assert config["model"]["tie_weights"] is True
    assert config["train"]["max_steps"] == 2
    assert config["train"]["batch_size"] == 4
    assert config["train"]["grad_accum_steps"] == 1
    assert config["train"]["device"] == "cpu"
    assert config["train"]["seed"] == 7

    tokenizer_stats = loaded["tokenizer"]
    assert set(tokenizer_stats) == {
        "vocab_size",
        "raw_chars_per_token",
        "clean_chars_per_token",
        "raw_bytes_per_token",
        "clean_bytes_per_token",
    }
    assert 257 <= tokenizer_stats["vocab_size"] <= 300
    assert tokenizer_stats["raw_chars_per_token"] > 0
    assert tokenizer_stats["clean_chars_per_token"] > 0
    assert (
        tokenizer_stats["raw_bytes_per_token"]
        >= tokenizer_stats["raw_chars_per_token"]
    )
    assert (
        tokenizer_stats["clean_bytes_per_token"]
        >= tokenizer_stats["clean_chars_per_token"]
    )

    assert (work_dir / "tokenizer.json").exists()
    shared_tok = BPETokenizer.load(work_dir / "tokenizer.json")
    assert shared_tok.vocab_size == tokenizer_stats["vocab_size"]

    raw_text = (cleaned_dir / "train_raw.txt").read_text(encoding="utf-8")
    clean_text = (cleaned_dir / "train.txt").read_text(encoding="utf-8")
    val_text = (cleaned_dir / "val.txt").read_text(encoding="utf-8")
    raw_ids = shared_tok.encode(raw_text)
    clean_ids = shared_tok.encode(clean_text)
    val_ids = shared_tok.encode(val_text)
    assert tokenizer_stats["raw_chars_per_token"] == pytest.approx(
        len(raw_text) / len(raw_ids)
    )
    assert tokenizer_stats["clean_chars_per_token"] == pytest.approx(
        len(clean_text) / len(clean_ids)
    )
    assert tokenizer_stats["raw_bytes_per_token"] == pytest.approx(
        len(raw_text.encode("utf-8")) / len(raw_ids)
    )
    assert tokenizer_stats["clean_bytes_per_token"] == pytest.approx(
        len(clean_text.encode("utf-8")) / len(clean_ids)
    )

    assert set(loaded["runs"]) == {"raw", "clean"}
    expected_run_keys = {
        "data_dir",
        "out_dir",
        "train_tokens",
        "val_tokens",
        "train_chars",
        "best_val_loss",
        "best_step",
        "final_val_loss",
        "final_val_perplexity",
        "eval_curve",
        "elapsed_s",
    }
    for name, text, ids in (
        ("raw", raw_text, raw_ids),
        ("clean", clean_text, clean_ids),
    ):
        run = loaded["runs"][name]
        assert set(run) == expected_run_keys
        assert run["data_dir"] == str(work_dir / name)
        assert run["out_dir"] == str(out_dir / name)
        assert run["train_tokens"] == len(ids)
        assert run["val_tokens"] == len(val_ids)
        assert run["train_chars"] == len(text)
        assert run["eval_curve"], f"{name} eval_curve is empty"
        for row in run["eval_curve"]:
            assert set(row) == {"step", "train_loss", "val_loss"}
            assert isinstance(row["step"], int)
            assert isinstance(row["train_loss"], float)
            assert isinstance(row["val_loss"], float)
        assert math.isfinite(run["final_val_loss"])
        assert run["final_val_loss"] > 0
        assert run["final_val_perplexity"] == pytest.approx(
            math.exp(run["final_val_loss"])
        )
        assert math.isfinite(run["best_val_loss"])
        assert run["best_step"] in (1, 2)
        assert run["elapsed_s"] >= 0

        split_dir = work_dir / name
        for filename in ("train.bin", "val.bin", "tokenizer.json", "meta.json"):
            assert (split_dir / filename).exists()
        meta = json.loads(
            (split_dir / "meta.json").read_text(encoding="utf-8")
        )
        assert set(meta) == {
            "vocab_size",
            "train_tokens",
            "val_tokens",
            "chars",
            "chars_per_token",
        }
        assert meta["vocab_size"] == tokenizer_stats["vocab_size"]
        assert meta["train_tokens"] == run["train_tokens"]
        assert meta["val_tokens"] == run["val_tokens"]
        assert meta["chars"] == run["train_chars"]
        assert meta["chars_per_token"] == pytest.approx(
            run["train_chars"] / run["train_tokens"]
        )

        assert (out_dir / name / "best.pt").exists()
        assert (out_dir / name / "latest.pt").exists()
        assert (out_dir / name / "log.csv").exists()

    assert (
        loaded["runs"]["raw"]["train_tokens"]
        > loaded["runs"]["clean"]["train_tokens"]
    )
    assert (work_dir / "raw" / "val.bin").read_bytes() == (
        work_dir / "clean" / "val.bin"
    ).read_bytes()

    comparison = loaded["comparison"]
    assert set(comparison) == {
        "delta_definition",
        "val_loss_delta",
        "val_loss_delta_pct",
        "perplexity_ratio",
        "tokens_seen",
        "eval_batches",
        "eval_tokens",
        "same_val_set",
        "same_seed",
        "same_steps",
    }
    raw_run = loaded["runs"]["raw"]
    clean_run = loaded["runs"]["clean"]
    expected_delta = raw_run["final_val_loss"] - clean_run["final_val_loss"]
    assert comparison["delta_definition"] == (
        "raw - clean; positive means cleaned data gave lower val loss"
    )
    assert comparison["val_loss_delta"] == pytest.approx(expected_delta)
    assert comparison["val_loss_delta_pct"] == pytest.approx(
        100.0 * expected_delta / raw_run["final_val_loss"]
    )
    assert comparison["perplexity_ratio"] == pytest.approx(
        raw_run["final_val_perplexity"] / clean_run["final_val_perplexity"]
    )
    assert comparison["tokens_seen"] == 2 * 4 * 1 * 16
    assert comparison["eval_batches"] == 2
    assert comparison["eval_tokens"] == 2 * 4 * 16
    assert comparison["same_val_set"] is True
    assert comparison["same_seed"] is True
    assert comparison["same_steps"] is True


def test_run_experiment_missing_cleaned_file(tmp_path):
    cleaned_dir = tmp_path / "cleaned"
    cleaned_dir.mkdir()
    config_path = _write_config(tmp_path)
    with pytest.raises(FileNotFoundError) as excinfo:
        run_experiment(
            config_path=str(config_path),
            cleaned_dir=str(cleaned_dir),
            work_dir=str(tmp_path / "work"),
            out_dir=str(tmp_path / "checkpoints"),
            results_path=str(tmp_path / "results.json"),
            max_steps=1,
            device="cpu",
            eval_batches=1,
        )
    message = str(excinfo.value)
    assert "train_raw.txt" in message
    assert "python -m tiny_llm.clean" in message


def test_cli_parser_defaults():
    args = build_parser().parse_args([])
    assert args.config == "configs/tiny.toml"
    assert args.cleaned_dir == "data/cleaned"
    assert args.work_dir == "data/phase2"
    assert args.out_dir == "checkpoints/phase2"
    assert args.results == "reports/phase2_results.json"
    assert args.max_steps is None
    assert args.device == "auto"
    assert args.eval_batches == 50
    assert args.seed is None


def test_cli_main_runs_experiment(tmp_path):
    cleaned_dir = tmp_path / "cleaned"
    _write_corpus(cleaned_dir)
    config_path = _write_config(tmp_path)
    results_path = tmp_path / "cli_results.json"
    rc = main(
        [
            "--config",
            str(config_path),
            "--cleaned-dir",
            str(cleaned_dir),
            "--work-dir",
            str(tmp_path / "cli_work"),
            "--out-dir",
            str(tmp_path / "cli_ckpt"),
            "--results",
            str(results_path),
            "--max-steps",
            "1",
            "--device",
            "cpu",
            "--eval-batches",
            "1",
            "--seed",
            "11",
        ]
    )
    assert rc == 0
    assert results_path.exists()
    results = json.loads(results_path.read_text(encoding="utf-8"))
    assert results["config"]["train"]["max_steps"] == 1
    assert results["config"]["train"]["seed"] == 11
    assert results["comparison"]["tokens_seen"] == 1 * 4 * 1 * 16
    assert results["comparison"]["eval_tokens"] == 1 * 4 * 16
