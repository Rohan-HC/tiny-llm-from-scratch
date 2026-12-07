from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict

import numpy as np
import pytest
import torch

from tiny_llm import eval_suite
from tiny_llm.config import ModelConfig
from tiny_llm.lora import apply_lora, save_lora
from tiny_llm.model import GPT
from tiny_llm.tokenizer import BPETokenizer

EOT = "<|endoftext|>"

_SENTENCES = (
    "Once upon a time a girl named Lily went to the park.",
    "One day a boy named Tom found a red ball.",
    "A kind child named Rose helped a lost dog.",
    "In a small village a boy named Max met a cat.",
    "Every morning a girl named Anna walked to school.",
    "Last summer a child named Ben built a small boat.",
    "One night a girl named Mia saw a bright star.",
    "A young boy named Sam played in the green yard.",
)


@pytest.fixture(scope="module")
def tiny_assets(tmp_path_factory):
    root = tmp_path_factory.mktemp("eval_suite_assets")
    corpus = EOT.join(_SENTENCES) + EOT
    tokenizer = BPETokenizer.train(corpus, vocab_size=320)
    tokenizer_path = root / "tokenizer.json"
    tokenizer.save(tokenizer_path)

    cleaned_dir = root / "cleaned"
    cleaned_dir.mkdir()
    (cleaned_dir / "train.txt").write_text(corpus, encoding="utf-8")
    (cleaned_dir / "val.txt").write_text(corpus, encoding="utf-8")

    ids = tokenizer.encode(corpus)
    repeats = max(1, 2048 // max(1, len(ids)) + 1)
    stream = ids * repeats
    split = len(stream) // 2
    data_dir = root / "data"
    data_dir.mkdir()
    np.asarray(stream[:split], dtype=np.uint16).tofile(data_dir / "train.bin")
    np.asarray(stream[split:], dtype=np.uint16).tofile(data_dir / "val.bin")
    (data_dir / "meta.json").write_text(
        json.dumps(
            {
                "vocab_size": tokenizer.vocab_size,
                "train_tokens": split,
                "val_tokens": len(stream) - split,
            }
        ),
        encoding="utf-8",
    )

    cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=128,
        n_layer=1,
        n_head=2,
        n_embd=16,
        dropout=0.0,
        tie_weights=True,
    )
    torch.manual_seed(0)
    model = GPT(cfg)
    checkpoint = root / "best.pt"
    torch.save(
        {"model": model.state_dict(), "model_config": asdict(cfg)}, checkpoint
    )

    adapter_model = copy.deepcopy(model)
    adapter_cfg = {
        "r": 2,
        "alpha": 4.0,
        "dropout": 0.0,
        "target_modules": ["qkv", "proj", "fc"],
    }
    apply_lora(
        adapter_model,
        r=adapter_cfg["r"],
        alpha=adapter_cfg["alpha"],
        dropout=adapter_cfg["dropout"],
        target_modules=tuple(adapter_cfg["target_modules"]),
    )
    torch.manual_seed(1)
    with torch.no_grad():
        for name, param in adapter_model.named_parameters():
            if name.endswith(".B"):
                param.normal_(mean=0.0, std=0.02)
    adapter_path = root / "adapter.pt"
    save_lora(adapter_model, adapter_path, adapter_cfg)

    return {
        "root": root,
        "checkpoint": checkpoint,
        "tokenizer": tokenizer_path,
        "data_dir": data_dir,
        "cleaned_dir": cleaned_dir,
        "adapter": adapter_path,
    }


def _base_kwargs(tiny_assets, tmp_path, **overrides):
    kwargs = {
        "checkpoint": tiny_assets["checkpoint"],
        "tokenizer_path": tiny_assets["tokenizer"],
        "data_dir": tiny_assets["data_dir"],
        "cleaned_dir": tiny_assets["cleaned_dir"],
        "lora_adapter": tiny_assets["adapter"],
        "results_path": tmp_path / "phase5_results.json",
        "report_path": tmp_path / "phase5.md",
        "chart_dir": tmp_path / "charts",
        "device": "cpu",
        "seed": 7,
        "max_batches": 2,
        "n_bins": 4,
        "judge_backend": "rubric",
        "generation_prompts": 2,
        "generation_seeds": (1,),
        "generation_tokens": 4,
        "train_seeds": (11, 12),
        "seed_steps": 5,
        "skip_seed_sweep": True,
        "force_train": False,
        "render_report": False,
    }
    kwargs.update(overrides)
    return kwargs


def test_run_eval_suite_writes_results_with_expected_schema(
    tiny_assets, tmp_path
):
    results_path = tmp_path / "nested" / "phase5_results.json"
    results = eval_suite.run_eval_suite(
        **_base_kwargs(tiny_assets, tmp_path, results_path=results_path)
    )

    assert results_path.is_file()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == results
    assert set(loaded) == {
        "config",
        "perplexity",
        "name_task",
        "generation",
        "judge",
        "calibration",
        "failures",
        "seed_sweep",
    }

    config = loaded["config"]
    assert config["checkpoint"] == str(tiny_assets["checkpoint"])
    assert config["tokenizer"] == str(tiny_assets["tokenizer"])
    assert config["data_dir"] == str(tiny_assets["data_dir"])
    assert config["cleaned_dir"] == str(tiny_assets["cleaned_dir"])
    assert config["lora_adapter"] == str(tiny_assets["adapter"])
    assert config["device"] == "cpu"
    assert config["dtype"] == "float32"
    assert config["seed"] == 7
    assert config["params"] > 0
    assert config["block_size"] == 128
    assert config["reproduce"].startswith("python -m tiny_llm.eval_suite")
    assert "--skip-seed-sweep" in config["reproduce"]
    assert "--no-report" in config["reproduce"]

    perplexity = loaded["perplexity"]
    assert perplexity["n_batches"] == 2
    assert perplexity["batch_size"] == 32
    assert perplexity["block_size"] == 128
    assert perplexity["n_tokens"] == 2 * 32 * 128
    assert len(perplexity["batch_losses"]) == 2
    assert perplexity["loss"] == pytest.approx(
        sum(perplexity["batch_losses"]) / 2
    )
    assert perplexity["perplexity"] == pytest.approx(
        math.exp(perplexity["loss"])
    )
    assert set(perplexity["ci"]) == {
        "estimate",
        "low",
        "high",
        "confidence",
        "n",
        "n_resamples",
    }
    assert perplexity["ci"]["n"] == 2

    name_task = loaded["name_task"]
    assert name_task["task"]["name"] == "name_extraction"
    assert name_task["task"]["question"] == "What is the name of the character?"
    assert name_task["task"]["n_train"] > 0
    assert name_task["task"]["n_eval"] == len(name_task["records"]) > 0
    assert name_task["task"]["unique_eval_names"] > 0
    assert name_task["model"]["kind"] == "lora"
    assert name_task["model"]["adapter"] == str(tiny_assets["adapter"])
    assert name_task["model"]["trainable_params"] > 0
    assert name_task["n_examples"] == len(name_task["records"])
    assert name_task["accuracy"] == pytest.approx(
        name_task["n_correct"] / name_task["n_examples"]
    )
    assert 0.0 <= name_task["accuracy"] <= 1.0
    assert name_task["accuracy_ci"]["n"] == name_task["n_examples"]
    assert (
        name_task["majority_baseline_accuracy"]
        == name_task["task"]["majority_baseline_accuracy"]
    )
    assert 0.0 <= name_task["baseline_accuracy"] <= 1.0
    assert name_task["target_loss"] >= 0.0
    assert name_task["target_perplexity"] == pytest.approx(
        math.exp(name_task["target_loss"])
    )
    for record in name_task["records"]:
        assert {
            "prompt",
            "answer",
            "prediction",
            "correct",
            "confidence",
            "target_loss",
            "hit_token_limit",
        } <= set(record)
        assert 0.0 <= record["confidence"] <= 1.0

    generation = loaded["generation"]
    assert generation["n_prompts"] == 2
    assert generation["sampling_seeds"] == [1]
    assert generation["max_new_tokens"] == 4
    assert generation["temperature"] == 0.8
    assert generation["top_k"] == 50
    assert generation["top_p"] == 0.95
    assert len(generation["records"]) == 2
    for record in generation["records"]:
        assert {
            "prompt",
            "prompt_ids",
            "continuation_ids",
            "continuation",
            "seed",
            "judge",
        } <= set(record)
        assert record["seed"] == 1
        assert len(record["continuation_ids"]) <= 4
        judge = record["judge"]
        assert {
            "score",
            "dimensions",
            "rationale",
            "backend",
            "cached",
        } <= set(judge)
        assert judge["backend"] == "rubric"
        assert 1.0 <= judge["score"] <= 5.0
        assert set(judge["dimensions"]) == {
            "coherence",
            "grammar",
            "creativity",
            "completeness",
        }
    scores = [record["judge"]["score"] for record in generation["records"]]
    assert generation["judge_score"]["mean"] == pytest.approx(
        sum(scores) / len(scores)
    )
    assert generation["judge_score"]["ci"]["n"] == len(scores)
    assert set(generation["dimension_means"]) == {
        "coherence",
        "grammar",
        "creativity",
        "completeness",
    }
    for dimension, mean_value in generation["dimension_means"].items():
        expected = sum(
            record["judge"]["dimensions"][dimension]
            for record in generation["records"]
        ) / len(generation["records"])
        assert mean_value == pytest.approx(expected)

    judge = loaded["judge"]
    assert judge["backend"] == "rubric"
    assert judge["llm_available"] is False
    assert judge["model"] is None
    assert judge["n_judged"] == 2
    assert "rubric" in judge["llm_note"].lower()
    assert "llm" in judge["llm_note"].lower()

    calibration = loaded["calibration"]
    next_token = calibration["next_token"]
    assert next_token["n_batches"] == 2
    assert next_token["n_bins"] == 4
    assert len(next_token["bins"]) == 4
    assert next_token["n_tokens"] == 2 * 32 * 128
    assert next_token["block_size"] == 128
    assert 0.0 <= next_token["ece"] <= 1.0
    assert 0.0 <= next_token["mce"] <= 1.0
    task_cal = calibration["task"]
    assert task_cal["n"] == name_task["n_examples"]
    assert task_cal["n_bins"] == 4
    assert len(task_cal["bins"]) == 4
    assert len(task_cal["records"]) == name_task["n_examples"]
    assert [record["confidence"] for record in name_task["records"]] == [
        record["confidence"] for record in task_cal["records"]
    ]
    assert [record["prediction"] for record in name_task["records"]] == [
        record["prediction"] for record in task_cal["records"]
    ]

    failures = loaded["failures"]
    assert set(failures) == {"name_task", "generation", "combined"}
    for key in ("name_task", "generation", "combined"):
        block = failures[key]
        assert {"total", "failures", "failure_rate", "categories"} <= set(block)
        assert 0.0 <= block["failure_rate"] <= 1.0
        for category in block["categories"]:
            assert {"name", "count", "rate", "examples"} <= set(category)
            assert len(category["examples"]) <= 3
    assert failures["name_task"]["total"] == name_task["n_examples"]
    assert failures["generation"]["total"] == len(generation["records"])
    assert failures["combined"]["total"] == (
        name_task["n_examples"] + len(generation["records"])
    )
    assert loaded["seed_sweep"] == {}


def test_run_eval_suite_renders_report_and_charts(tiny_assets, tmp_path):
    results_path = tmp_path / "phase5_results.json"
    report_path = tmp_path / "phase5.md"
    chart_dir = tmp_path / "charts"
    results = eval_suite.run_eval_suite(
        **_base_kwargs(
            tiny_assets,
            tmp_path,
            results_path=results_path,
            report_path=report_path,
            chart_dir=chart_dir,
            max_batches=1,
            render_report=True,
        )
    )

    assert report_path.is_file()
    markdown = report_path.read_text(encoding="utf-8")
    assert "# Phase 5" in markdown
    assert "## Perplexity" in markdown
    assert "## Name-extraction task" in markdown
    assert "## Generation and LLM judge" in markdown
    assert "## Calibration" in markdown
    assert "## What failed / caveats" in markdown
    assert "## Seed variance" in markdown
    assert "No seed sweep recorded" in markdown
    assert "deterministic rubric" in markdown

    calibration_chart = chart_dir / "phase5_calibration.png"
    assert calibration_chart.is_file()
    assert calibration_chart.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    has_failures = any(
        category["count"] > 0
        for key in ("name_task", "generation")
        for category in results["failures"][key]["categories"]
    )
    failures_chart = chart_dir / "phase5_failures.png"
    if has_failures:
        assert failures_chart.is_file()
        assert failures_chart.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert not (chart_dir / "phase5_seeds.png").exists()


def test_run_eval_suite_without_adapter_uses_base_model(tiny_assets, tmp_path):
    missing_adapter = tmp_path / "missing_adapter.pt"
    results = eval_suite.run_eval_suite(
        **_base_kwargs(
            tiny_assets,
            tmp_path,
            lora_adapter=missing_adapter,
            max_batches=1,
            generation_tokens=2,
        )
    )

    assert results["name_task"]["model"]["kind"] == "base"
    assert results["name_task"]["model"]["adapter"] is None
    assert results["name_task"]["model"]["trainable_params"] == 0
    assert results["name_task"]["accuracy"] == pytest.approx(
        results["name_task"]["baseline_accuracy"]
    )
    assert results["config"]["lora_adapter"] == str(missing_adapter)
    assert results["judge"]["backend"] == "rubric"
    assert results["judge"]["llm_available"] is False


def test_run_eval_suite_seed_sweep_uses_runner(
    tiny_assets, tmp_path, monkeypatch
):
    calls = {}
    fake_sweep = {
        "seeds": [11, 12],
        "max_steps": 5,
        "per_seed": [
            {
                "seed": 11,
                "checkpoint": "checkpoints/phase5/seed_11/best.pt",
                "perplexity": 10.0,
                "loss": 2.3,
                "ece": 0.05,
                "judge_score": 3.0,
                "n_tokens": 100,
                "judge_backend": "rubric",
            },
            {
                "seed": 12,
                "checkpoint": "checkpoints/phase5/seed_12/best.pt",
                "perplexity": 11.0,
                "loss": 2.4,
                "ece": 0.07,
                "judge_score": 3.2,
                "n_tokens": 100,
                "judge_backend": "rubric",
            },
        ],
        "summary": {
            "perplexity": {
                "mean": 10.5,
                "std": 0.5,
                "ci_low": 9.0,
                "ci_high": 12.0,
                "n": 2,
            },
            "ece": {
                "mean": 0.06,
                "std": 0.01,
                "ci_low": 0.04,
                "ci_high": 0.08,
                "n": 2,
            },
            "judge_score": {
                "mean": 3.1,
                "std": 0.1,
                "ci_low": 2.9,
                "ci_high": 3.3,
                "n": 2,
            },
        },
    }

    def fake_run_seed_sweep(**kwargs):
        calls.update(kwargs)
        return fake_sweep

    monkeypatch.setattr(eval_suite, "run_seed_sweep", fake_run_seed_sweep)
    results = eval_suite.run_eval_suite(
        **_base_kwargs(
            tiny_assets,
            tmp_path,
            skip_seed_sweep=False,
            force_train=True,
            train_seeds=(11, 12),
            seed_steps=5,
            max_batches=1,
            generation_tokens=2,
        )
    )

    assert results["seed_sweep"] == fake_sweep
    assert calls == {
        "seeds": (11, 12),
        "data_dir": str(tiny_assets["data_dir"]),
        "cleaned_dir": str(tiny_assets["cleaned_dir"]),
        "tokenizer_path": str(tiny_assets["tokenizer"]),
        "out_dir": "checkpoints/phase5",
        "max_steps": 5,
        "device": "cpu",
        "force_train": True,
        "max_batches": 1,
        "n_bins": 4,
        "generation_prompts": 8,
        "judge_backend": "rubric",
    }
    reproduce = results["config"]["reproduce"]
    assert "--train-seeds 11,12" in reproduce
    assert "--seed-steps 5" in reproduce
    assert "--force-train" in reproduce
    assert "--skip-seed-sweep" not in reproduce


def test_cli_main_writes_results_without_report(tiny_assets, tmp_path, capsys):
    results_path = tmp_path / "cli_results.json"
    report_path = tmp_path / "cli_report.md"
    chart_dir = tmp_path / "cli_charts"
    exit_code = eval_suite.main(
        [
            "--checkpoint",
            str(tiny_assets["checkpoint"]),
            "--tokenizer",
            str(tiny_assets["tokenizer"]),
            "--data-dir",
            str(tiny_assets["data_dir"]),
            "--cleaned-dir",
            str(tiny_assets["cleaned_dir"]),
            "--lora-adapter",
            str(tiny_assets["adapter"]),
            "--results",
            str(results_path),
            "--report",
            str(report_path),
            "--chart-dir",
            str(chart_dir),
            "--device",
            "cpu",
            "--seed",
            "3",
            "--max-batches",
            "1",
            "--n-bins",
            "4",
            "--judge-backend",
            "rubric",
            "--generation-prompts",
            "2",
            "--generation-seeds",
            "1,2",
            "--generation-tokens",
            "3",
            "--skip-seed-sweep",
            "--no-report",
        ]
    )

    assert exit_code == 0
    assert results_path.is_file()
    assert not report_path.exists()
    assert not chart_dir.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded["config"]["seed"] == 3
    assert loaded["generation"]["sampling_seeds"] == [1, 2]
    assert len(loaded["generation"]["records"]) == 4
    assert loaded["seed_sweep"] == {}
    output = capsys.readouterr().out
    assert "Perplexity:" in output
    assert "Name accuracy:" in output
    assert "Judge score:" in output
    assert "Calibration:" in output
    assert "Top failure categories:" in output
    assert "Seed sweep: skipped" in output
    assert str(results_path) in output
    assert str(report_path) not in output


def test_parse_seed_list():
    assert eval_suite._parse_seed_list("1, 2,3") == (1, 2, 3)
    assert eval_suite._parse_seed_list("1337") == (1337,)
    with pytest.raises(ValueError):
        eval_suite._parse_seed_list("")
    with pytest.raises(ValueError):
        eval_suite._parse_seed_list("1,abc")
