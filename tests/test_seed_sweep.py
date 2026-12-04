"""Tests for the Phase 5 multi-seed sweep."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

import tiny_llm.seed_sweep as seed_sweep
from tiny_llm.config import ModelConfig
from tiny_llm.judge import JudgeResult
from tiny_llm.model import GPT
from tiny_llm.seed_sweep import (
    evaluate_seed,
    main,
    mean_ci,
    run_seed_sweep,
    train_seed_model,
)
from tiny_llm.tokenizer import BPETokenizer

EOT = "<|endoftext|>"


def _write_tiny_data(
    data_dir: Path,
    vocab_size: int = 32,
    n_tokens: int = 256,
    seed: int = 0,
) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for name in ("train.bin", "val.bin"):
        tokens = rng.integers(0, vocab_size, size=n_tokens, dtype=np.uint16)
        tokens.tofile(data_dir / name)
    meta = {
        "vocab_size": vocab_size,
        "train_tokens": n_tokens,
        "val_tokens": n_tokens,
    }
    (data_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return data_dir


def _write_tiny_config(
    path: Path,
    data_dir: Path,
    out_dir: Path,
    *,
    vocab_size: int = 32,
    block_size: int = 8,
    max_steps: int = 5,
    eval_interval: int = 5,
    log_interval: int = 1,
) -> Path:
    path.write_text(
        "\n".join(
            [
                "[model]",
                f"vocab_size = {vocab_size}",
                f"block_size = {block_size}",
                "n_layer = 1",
                "n_head = 2",
                "n_embd = 16",
                "dropout = 0.0",
                "tie_weights = true",
                "",
                "[train]",
                f'data_dir = "{data_dir.as_posix()}"',
                f'out_dir = "{out_dir.as_posix()}"',
                "batch_size = 4",
                "grad_accum_steps = 1",
                f"max_steps = {max_steps}",
                f"eval_interval = {eval_interval}",
                "eval_iters = 1",
                "learning_rate = 1e-2",
                "min_lr = 1e-3",
                "warmup_steps = 1",
                "weight_decay = 0.0",
                "grad_clip = 1.0",
                "seed = 1337",
                'device = "cpu"',
                'dtype = "float32"',
                f"log_interval = {log_interval}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _tiny_tokenizer(vocab_size: int = 270) -> BPETokenizer:
    text = (
        "Once upon a time there was a little girl named Lily. "
        "She loved to play in the park with her friends. "
        "A little dog ran fast and the cat slept in the warm sun. "
    ) * 4
    return BPETokenizer.train(text, vocab_size=vocab_size)


def _write_cleaned_val(cleaned_dir: Path) -> Path:
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    docs = [
        (
            "Once upon a time there was a little girl named Lily. "
            "She loved to play in the park."
        ),
        "A little dog ran fast in the big green park. He was very happy.",
        "The cat slept in the warm sun all day long. Then it woke up.",
    ]
    path = cleaned_dir / "val.txt"
    path.write_text(EOT.join(docs), encoding="utf-8")
    return path


def _save_tiny_checkpoint(
    path: Path,
    vocab_size: int = 270,
    block_size: int = 16,
    seed: int = 0,
) -> Path:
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
    model = GPT(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "model_config": asdict(cfg)}, path)
    return path


class _FixedJudge:
    backend = "fixed"

    def __init__(self, score: float = 4.25) -> None:
        self.score_value = score
        self.calls: list[tuple[str, str]] = []

    def score(self, prompt: str, response: str) -> JudgeResult:
        self.calls.append((prompt, response))
        return JudgeResult(
            score=self.score_value,
            dimensions={"coherence": 4.0},
            rationale="fixed",
            backend=self.backend,
        )


def test_mean_ci_known_values():
    result = mean_ci([1.0, 2.0, 3.0])
    assert set(result) == {"mean", "std", "ci_low", "ci_high", "n"}
    assert result["mean"] == pytest.approx(2.0)
    assert result["std"] == pytest.approx(1.0)
    half = 4.303 / math.sqrt(3)
    assert result["ci_low"] == pytest.approx(2.0 - half)
    assert result["ci_high"] == pytest.approx(2.0 + half)
    assert result["n"] == 3
    assert isinstance(result["n"], int)
    for key in ("mean", "std", "ci_low", "ci_high"):
        assert isinstance(result[key], float)


def test_mean_ci_single_value():
    result = mean_ci([5.0])
    assert result == {
        "mean": 5.0,
        "std": 0.0,
        "ci_low": 5.0,
        "ci_high": 5.0,
        "n": 1,
    }


def test_mean_ci_two_values_uses_df_one():
    result = mean_ci([1.0, 3.0])
    assert result["mean"] == pytest.approx(2.0)
    assert result["std"] == pytest.approx(math.sqrt(2.0))
    assert result["ci_low"] == pytest.approx(2.0 - 12.706)
    assert result["ci_high"] == pytest.approx(2.0 + 12.706)
    assert result["n"] == 2


def test_mean_ci_normal_fallback_above_30_degrees_of_freedom():
    values = [float(i) for i in range(32)]
    result = mean_ci(values)
    std = math.sqrt(sum((value - 15.5) ** 2 for value in values) / 31)
    assert result["std"] == pytest.approx(std)
    half = 1.96 * std / math.sqrt(32)
    assert result["ci_low"] == pytest.approx(15.5 - half)
    assert result["ci_high"] == pytest.approx(15.5 + half)


def test_mean_ci_confidence_levels():
    values = [1.0, 2.0, 3.0]
    for confidence, critical in ((0.90, 2.920), (0.99, 9.925)):
        result = mean_ci(values, confidence=confidence)
        half = critical / math.sqrt(3)
        assert result["ci_low"] == pytest.approx(2.0 - half)
        assert result["ci_high"] == pytest.approx(2.0 + half)


def test_mean_ci_deterministic():
    values = [1.5, 2.5, 4.0, 8.25]
    assert mean_ci(values) == mean_ci(values)


@pytest.mark.parametrize(
    "values, confidence",
    [
        ([], 0.95),
        ([1.0], 0.5),
        ([float("nan")], 0.95),
        ([1.0, float("inf")], 0.95),
        (None, 0.95),
        (["not-a-number"], 0.95),
    ],
)
def test_mean_ci_invalid_raises(values, confidence):
    with pytest.raises(ValueError):
        mean_ci(values, confidence=confidence)


def test_train_seed_model_trains_and_writes_checkpoints(tmp_path):
    data_dir = _write_tiny_data(tmp_path / "data", vocab_size=32)
    out_dir = tmp_path / "out"
    config_path = _write_tiny_config(
        tmp_path / "tiny.toml", data_dir, out_dir, max_steps=5
    )

    best_path = train_seed_model(
        seed=1,
        data_dir=data_dir,
        out_dir=out_dir,
        max_steps=5,
        config_path=config_path,
        device="cpu",
        eval_interval=5,
        log_interval=1,
    )

    assert best_path == out_dir / "seed_1" / "best.pt"
    assert best_path.is_file()
    assert (out_dir / "seed_1" / "latest.pt").is_file()
    assert (out_dir / "seed_1" / "log.csv").is_file()

    payload = torch.load(best_path, map_location="cpu", weights_only=True)
    assert payload["model_config"]["vocab_size"] == 32
    assert payload["train_config"]["seed"] == 1
    assert payload["train_config"]["max_steps"] == 5
    assert payload["train_config"]["data_dir"] == str(data_dir)
    assert payload["train_config"]["out_dir"] == str(out_dir / "seed_1")
    assert payload["train_config"]["device"] == "cpu"
    assert payload["train_config"]["eval_interval"] == 5
    assert payload["train_config"]["log_interval"] == 1


def test_train_seed_model_skips_existing_checkpoint(tmp_path, monkeypatch):
    out_dir = tmp_path / "out"
    best_path = out_dir / "seed_7" / "best.pt"
    best_path.parent.mkdir(parents=True)
    best_path.write_bytes(b"existing")

    def fail_train(cfg):
        raise AssertionError("train should not be called")

    monkeypatch.setattr(seed_sweep.train_module, "train", fail_train)
    result = train_seed_model(
        seed=7,
        out_dir=out_dir,
        config_path=tmp_path / "missing.toml",
        device="cpu",
    )
    assert result == best_path


def test_train_seed_model_force_retrains_with_overrides(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    config_path = _write_tiny_config(tmp_path / "tiny.toml", data_dir, out_dir)
    existing = out_dir / "seed_3" / "best.pt"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"stale")

    calls = []

    def fake_train(cfg):
        calls.append(cfg)
        run_dir = Path(cfg.train.out_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "best.pt").write_bytes(b"fresh")
        return {"best_path": str(run_dir / "best.pt")}

    monkeypatch.setattr(seed_sweep.train_module, "train", fake_train)
    result = train_seed_model(
        seed=3,
        data_dir=data_dir,
        out_dir=out_dir,
        max_steps=11,
        config_path=config_path,
        device="cpu",
        eval_interval=4,
        log_interval=2,
        force=True,
    )

    assert result == existing
    assert result.read_bytes() == b"fresh"
    assert len(calls) == 1
    cfg = calls[0]
    assert cfg.train.data_dir == str(data_dir)
    assert cfg.train.out_dir == str(out_dir / "seed_3")
    assert cfg.train.max_steps == 11
    assert cfg.train.seed == 3
    assert cfg.train.device == "cpu"
    assert cfg.train.eval_interval == 4
    assert cfg.train.log_interval == 2
    assert cfg.model.vocab_size == 32


def test_train_seed_model_raises_when_checkpoint_missing(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    config_path = _write_tiny_config(tmp_path / "tiny.toml", data_dir, out_dir)
    monkeypatch.setattr(seed_sweep.train_module, "train", lambda cfg: {})
    with pytest.raises(FileNotFoundError):
        train_seed_model(
            seed=5,
            data_dir=data_dir,
            out_dir=out_dir,
            config_path=config_path,
            device="cpu",
            force=True,
        )


def test_evaluate_seed_returns_metrics(tmp_path):
    vocab_size = 270
    data_dir = _write_tiny_data(
        tmp_path / "data", vocab_size=vocab_size, n_tokens=512
    )
    cleaned_dir = tmp_path / "cleaned"
    _write_cleaned_val(cleaned_dir)
    tokenizer = _tiny_tokenizer(vocab_size=vocab_size)
    checkpoint = _save_tiny_checkpoint(
        tmp_path / "ckpt" / "best.pt", vocab_size=vocab_size, block_size=16
    )

    result = evaluate_seed(
        checkpoint,
        tokenizer,
        data_dir,
        cleaned_dir,
        "cpu",
        seed=7,
        max_batches=2,
        n_bins=5,
        generation_prompts=2,
    )

    assert set(result) == {
        "seed",
        "checkpoint",
        "perplexity",
        "loss",
        "ece",
        "judge_score",
        "n_tokens",
        "judge_backend",
    }
    assert result["seed"] == 7 and isinstance(result["seed"], int)
    assert result["checkpoint"] == str(checkpoint)
    assert isinstance(result["perplexity"], float)
    assert isinstance(result["loss"], float)
    assert isinstance(result["ece"], float)
    assert isinstance(result["judge_score"], float)
    assert isinstance(result["n_tokens"], int)
    assert result["judge_backend"] == "rubric"
    assert result["perplexity"] == pytest.approx(math.exp(result["loss"]))
    assert result["loss"] > 0.0
    assert 0.0 <= result["ece"] <= 1.0
    assert 1.0 <= result["judge_score"] <= 5.0
    assert result["n_tokens"] == 2 * 32 * 16

    again = evaluate_seed(
        checkpoint,
        tokenizer,
        data_dir,
        cleaned_dir,
        "cpu",
        seed=7,
        max_batches=2,
        n_bins=5,
        generation_prompts=2,
    )
    assert again == result


def test_evaluate_seed_uses_given_judge(tmp_path):
    vocab_size = 270
    data_dir = _write_tiny_data(
        tmp_path / "data", vocab_size=vocab_size, n_tokens=256
    )
    cleaned_dir = tmp_path / "cleaned"
    _write_cleaned_val(cleaned_dir)
    tokenizer = _tiny_tokenizer(vocab_size=vocab_size)
    checkpoint = _save_tiny_checkpoint(
        tmp_path / "ckpt" / "best.pt", vocab_size=vocab_size, block_size=16
    )
    judge = _FixedJudge(score=4.25)

    result = evaluate_seed(
        checkpoint,
        tokenizer,
        data_dir,
        cleaned_dir,
        torch.device("cpu"),
        seed=11,
        max_batches=1,
        n_bins=4,
        generation_prompts=2,
        judge=judge,
    )

    assert result["judge_score"] == pytest.approx(4.25)
    assert result["judge_backend"] == "fixed"
    assert len(judge.calls) == 2


def test_evaluate_seed_wires_eval_calls(tmp_path, monkeypatch):
    calls = {}

    class _StubModel:
        def to(self, *args, **kwargs):
            return self

        def eval(self):
            return self

    def fake_load_model(checkpoint, device):
        calls["load_model"] = (checkpoint, device)
        return _StubModel(), {}

    def fake_perplexity(model, data_dir, device, **kwargs):
        calls["perplexity"] = (data_dir, device, kwargs)
        return {"loss": 2.0, "perplexity": math.exp(2.0), "n_tokens": 1234}

    def fake_calibration(model, data_dir, device, **kwargs):
        calls["calibration"] = (data_dir, device, kwargs)
        return {"ece": 0.125}

    def fake_prompts(path, **kwargs):
        calls["prompts"] = (path, kwargs)
        return ["prompt one", "prompt two"]

    def fake_generation(model, tokenizer, prompts, device, **kwargs):
        calls["generation"] = (prompts, device, kwargs)
        return [
            {"prompt": "prompt one", "continuation": "a"},
            {"prompt": "prompt two", "continuation": "b"},
        ]

    def fake_judge_responses(judge, records, **kwargs):
        calls["judge_responses"] = (judge, records)
        return [{**record, "judge": {"score": 3.0}} for record in records]

    monkeypatch.setattr(seed_sweep, "load_model", fake_load_model)
    monkeypatch.setattr(seed_sweep, "evaluate_perplexity", fake_perplexity)
    monkeypatch.setattr(seed_sweep, "next_token_calibration", fake_calibration)
    monkeypatch.setattr(seed_sweep, "load_prompts_from_text", fake_prompts)
    monkeypatch.setattr(seed_sweep, "evaluate_generation", fake_generation)
    monkeypatch.setattr(seed_sweep, "judge_responses", fake_judge_responses)

    judge = _FixedJudge()
    result = evaluate_seed(
        "ckpt.pt",
        "tok",
        "data",
        "cleaned",
        "cpu",
        42,
        max_batches=50,
        n_bins=7,
        generation_prompts=3,
        generation_seed=99,
        judge=judge,
    )

    assert calls["load_model"] == ("ckpt.pt", torch.device("cpu"))
    assert calls["perplexity"][0] == "data"
    assert calls["perplexity"][2] == {"max_batches": 50, "seed": 42}
    assert calls["calibration"][2] == {
        "max_batches": 20,
        "n_bins": 7,
        "seed": 42,
    }
    assert calls["prompts"][0] == Path("cleaned") / "val.txt"
    assert calls["prompts"][1] == {"n_prompts": 3, "seed": 99}
    assert calls["generation"][0] == ["prompt one", "prompt two"]
    assert calls["generation"][2] == {"max_new_tokens": 48, "seed": 99}
    assert calls["judge_responses"][0] is judge
    assert result["seed"] == 42
    assert result["checkpoint"] == "ckpt.pt"
    assert result["perplexity"] == pytest.approx(math.exp(2.0))
    assert result["loss"] == 2.0
    assert result["ece"] == 0.125
    assert result["judge_score"] == 3.0
    assert result["n_tokens"] == 1234
    assert result["judge_backend"] == "fixed"


def test_evaluate_seed_no_prompts_scores_zero(monkeypatch):
    class _StubModel:
        def to(self, *args, **kwargs):
            return self

        def eval(self):
            return self

    monkeypatch.setattr(
        seed_sweep, "load_model", lambda checkpoint, device: (_StubModel(), {})
    )
    monkeypatch.setattr(
        seed_sweep,
        "evaluate_perplexity",
        lambda model, data_dir, device, **kwargs: {
            "loss": 1.0,
            "perplexity": math.exp(1.0),
            "n_tokens": 10,
        },
    )
    monkeypatch.setattr(
        seed_sweep,
        "next_token_calibration",
        lambda model, data_dir, device, **kwargs: {"ece": 0.0},
    )
    monkeypatch.setattr(
        seed_sweep, "load_prompts_from_text", lambda path, **kwargs: []
    )
    monkeypatch.setattr(
        seed_sweep,
        "evaluate_generation",
        lambda model, tokenizer, prompts, device, **kwargs: [],
    )
    monkeypatch.setattr(
        seed_sweep, "judge_responses", lambda judge, records, **kwargs: []
    )

    result = evaluate_seed(
        "ckpt.pt", "tok", "data", "cleaned", "cpu", 1, judge=_FixedJudge()
    )
    assert result["judge_score"] == 0.0
    assert result["judge_backend"] == "fixed"


def test_run_seed_sweep_collects_rows_and_summary(tmp_path, monkeypatch):
    tokenizer_path = tmp_path / "tokenizer.json"
    _tiny_tokenizer().save(tokenizer_path)

    train_calls = []
    eval_calls = []
    judge_calls = []

    class _StubJudge:
        backend = "stub"

    stub_judge = _StubJudge()

    def fake_make_judge(backend):
        judge_calls.append(backend)
        return stub_judge

    def fake_train_seed_model(seed, **kwargs):
        train_calls.append((seed, kwargs))
        return Path(kwargs["out_dir"]) / f"seed_{seed}" / "best.pt"

    def fake_evaluate_seed(
        checkpoint, tokenizer, data_dir, cleaned_dir, device, seed, **kwargs
    ):
        eval_calls.append(
            {
                "checkpoint": checkpoint,
                "tokenizer": tokenizer,
                "data_dir": data_dir,
                "cleaned_dir": cleaned_dir,
                "device": device,
                "seed": seed,
                **kwargs,
            }
        )
        return {
            "seed": seed,
            "checkpoint": str(checkpoint),
            "perplexity": 10.0 + seed,
            "loss": math.log(10.0 + seed),
            "ece": 0.05,
            "judge_score": 3.0 + seed / 100.0,
            "n_tokens": 100,
            "judge_backend": "stub",
        }

    monkeypatch.setattr(seed_sweep, "make_judge", fake_make_judge)
    monkeypatch.setattr(seed_sweep, "train_seed_model", fake_train_seed_model)
    monkeypatch.setattr(seed_sweep, "evaluate_seed", fake_evaluate_seed)

    result = run_seed_sweep(
        seeds=(1, 2),
        data_dir="data",
        cleaned_dir="cleaned",
        tokenizer_path=tokenizer_path,
        out_dir="out",
        max_steps=7,
        device="cpu",
        force_train=True,
        max_batches=3,
        n_bins=4,
        generation_prompts=2,
        judge_backend="rubric",
    )

    assert result["seeds"] == [1, 2]
    assert result["max_steps"] == 7
    assert [row["seed"] for row in result["per_seed"]] == [1, 2]
    assert judge_calls == ["rubric"]
    assert len(train_calls) == 2
    for (seed, kwargs), call in zip(train_calls, eval_calls):
        assert kwargs == {
            "data_dir": "data",
            "out_dir": "out",
            "max_steps": 7,
            "device": "cpu",
            "force": True,
        }
        assert call["checkpoint"] == Path("out") / f"seed_{seed}" / "best.pt"
        assert call["tokenizer"] is eval_calls[0]["tokenizer"]
        assert call["device"] == torch.device("cpu")
        assert call["judge"] is stub_judge
        assert call["max_batches"] == 3
        assert call["n_bins"] == 4
        assert call["generation_prompts"] == 2

    summary = result["summary"]
    assert set(summary) == {"perplexity", "ece", "judge_score"}
    assert summary["perplexity"] == mean_ci([11.0, 12.0])
    assert summary["ece"] == mean_ci([0.05, 0.05])
    assert summary["judge_score"] == mean_ci([3.01, 3.02])


def test_run_seed_sweep_end_to_end_tiny(tmp_path, monkeypatch):
    vocab_size = 270
    data_dir = _write_tiny_data(
        tmp_path / "data", vocab_size=vocab_size, n_tokens=512
    )
    cleaned_dir = tmp_path / "cleaned"
    _write_cleaned_val(cleaned_dir)
    tokenizer = _tiny_tokenizer(vocab_size=vocab_size)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    out_dir = tmp_path / "out"
    config_path = _write_tiny_config(
        tmp_path / "tiny.toml",
        data_dir,
        out_dir,
        vocab_size=vocab_size,
        block_size=16,
        max_steps=2,
        eval_interval=2,
        log_interval=1,
    )

    real_train_seed_model = seed_sweep.train_seed_model

    def tiny_train_seed_model(seed, data_dir, out_dir, max_steps, device, force):
        return real_train_seed_model(
            seed,
            data_dir=data_dir,
            out_dir=out_dir,
            max_steps=max_steps,
            config_path=config_path,
            device=device,
            eval_interval=max_steps,
            log_interval=max_steps,
            force=force,
        )

    monkeypatch.setattr(seed_sweep, "train_seed_model", tiny_train_seed_model)

    result = run_seed_sweep(
        seeds=(1, 2),
        data_dir=data_dir,
        cleaned_dir=cleaned_dir,
        tokenizer_path=tokenizer_path,
        out_dir=out_dir,
        max_steps=2,
        device="cpu",
        max_batches=1,
        n_bins=4,
        generation_prompts=1,
    )

    assert result["seeds"] == [1, 2]
    assert result["max_steps"] == 2
    assert len(result["per_seed"]) == 2
    for row in result["per_seed"]:
        assert (out_dir / f"seed_{row['seed']}" / "best.pt").is_file()
        assert row["judge_backend"] == "rubric"
        assert row["perplexity"] == pytest.approx(math.exp(row["loss"]))
        assert row["n_tokens"] == 1 * 32 * 16
        assert 0.0 <= row["ece"] <= 1.0
        assert 1.0 <= row["judge_score"] <= 5.0
    assert result["summary"]["perplexity"]["n"] == 2
    assert result["summary"]["perplexity"]["mean"] == pytest.approx(
        sum(row["perplexity"] for row in result["per_seed"]) / 2
    )


def test_run_seed_sweep_empty_seeds_raises():
    with pytest.raises(ValueError):
        run_seed_sweep(seeds=())
    with pytest.raises(ValueError):
        run_seed_sweep(seeds=[])


def _fake_results() -> dict:
    rows = [
        {
            "seed": 1,
            "checkpoint": "out/seed_1/best.pt",
            "perplexity": 10.0,
            "loss": math.log(10.0),
            "ece": 0.05,
            "judge_score": 3.5,
            "n_tokens": 100,
            "judge_backend": "rubric",
        },
        {
            "seed": 2,
            "checkpoint": "out/seed_2/best.pt",
            "perplexity": 11.0,
            "loss": math.log(11.0),
            "ece": 0.06,
            "judge_score": 3.7,
            "n_tokens": 100,
            "judge_backend": "rubric",
        },
    ]
    return {
        "seeds": [1, 2],
        "max_steps": 4,
        "per_seed": rows,
        "summary": {
            "perplexity": mean_ci([row["perplexity"] for row in rows]),
            "ece": mean_ci([row["ece"] for row in rows]),
            "judge_score": mean_ci([row["judge_score"] for row in rows]),
        },
    }


def test_main_writes_results_and_prints(tmp_path, monkeypatch, capsys):
    captured = {}

    def fake_run_seed_sweep(**kwargs):
        captured.update(kwargs)
        return _fake_results()

    monkeypatch.setattr(seed_sweep, "run_seed_sweep", fake_run_seed_sweep)
    results_path = tmp_path / "reports" / "seed_sweep.json"

    exit_code = main(
        [
            "--seeds",
            "1, 2",
            "--data-dir",
            "d",
            "--cleaned-dir",
            "c",
            "--tokenizer",
            "t.json",
            "--out-dir",
            "o",
            "--max-steps",
            "4",
            "--device",
            "cpu",
            "--force-train",
            "--max-batches",
            "3",
            "--n-bins",
            "5",
            "--generation-prompts",
            "2",
            "--judge-backend",
            "rubric",
            "--results",
            str(results_path),
        ]
    )

    assert exit_code == 0
    assert captured == {
        "seeds": [1, 2],
        "data_dir": "d",
        "cleaned_dir": "c",
        "tokenizer_path": "t.json",
        "out_dir": "o",
        "max_steps": 4,
        "device": "cpu",
        "force_train": True,
        "max_batches": 3,
        "n_bins": 5,
        "generation_prompts": 2,
        "judge_backend": "rubric",
    }
    assert results_path.is_file()
    saved = json.loads(results_path.read_text(encoding="utf-8"))
    assert saved["seeds"] == [1, 2]
    assert saved["summary"]["perplexity"]["mean"] == pytest.approx(10.5)
    output = capsys.readouterr().out
    assert "Seed sweep: 2 seed(s), max_steps=4" in output
    assert "perplexity: mean=10.5000" in output
    assert str(results_path) in output


def test_main_without_results_prints_only(monkeypatch, capsys):
    def fake_run_seed_sweep(**kwargs):
        return _fake_results()

    monkeypatch.setattr(seed_sweep, "run_seed_sweep", fake_run_seed_sweep)
    exit_code = main(["--seeds", "1,2", "--max-steps", "4"])
    assert exit_code == 0
    output = capsys.readouterr().out
    assert "Seed sweep: 2 seed(s), max_steps=4" in output
    assert "results:" not in output


def test_main_reports_value_error(monkeypatch):
    def fail(**kwargs):
        raise ValueError("seeds must not be empty")

    monkeypatch.setattr(seed_sweep, "run_seed_sweep", fail)
    with pytest.raises(SystemExit) as excinfo:
        main(["--seeds", "1"])
    assert "seeds must not be empty" in str(excinfo.value)


def test_main_rejects_empty_seed_list():
    with pytest.raises(SystemExit):
        main(["--seeds", ""])
