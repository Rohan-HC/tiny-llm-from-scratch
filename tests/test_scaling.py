from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tiny_llm.scaling import (
    FORMULA,
    SIZES,
    build_parser,
    fit_scaling_law,
    main,
    predict_loss,
    run_scaling,
    select_sizes,
)
from tiny_llm.tokenizer import BPETokenizer

TINY_CONFIG = """\
[model]
vocab_size = 300
block_size = 16
dropout = 0.0
tie_weights = true

[train]
batch_size = 4
grad_accum_steps = 1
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

TINY_SIZES = [
    {"name": "t1", "n_layer": 1, "n_head": 2, "n_embd": 16, "fit": True},
    {"name": "t2", "n_layer": 2, "n_head": 2, "n_embd": 24, "fit": True},
    {"name": "t3", "n_layer": 2, "n_head": 2, "n_embd": 32, "fit": False},
]

RUN_KEYS = {
    "name",
    "n_layer",
    "n_head",
    "n_embd",
    "fit",
    "params",
    "non_embedding_params",
    "train_tokens",
    "val_tokens",
    "best_val_loss",
    "final_val_loss",
    "final_val_perplexity",
    "elapsed_s",
    "eval_curve",
    "out_dir",
}


def _write_dataset(data_dir: Path) -> dict:
    data_dir.mkdir(parents=True, exist_ok=True)
    train_docs = [
        f"the quick brown fox number {i} jumps over the lazy dog "
        f"near the quiet river {i % 17}."
        for i in range(120)
    ]
    val_docs = [
        f"a lazy dog number {i} sleeps beside the quiet river {i % 13}."
        for i in range(30)
    ]
    train_text = "<|endoftext|>".join(train_docs)
    val_text = "<|endoftext|>".join(val_docs)
    tokenizer = BPETokenizer.train(train_text, vocab_size=300)
    tokenizer.save(data_dir / "tokenizer.json")
    train_ids = tokenizer.encode(train_text)
    val_ids = tokenizer.encode(val_text)
    np.asarray(train_ids, dtype=np.uint16).tofile(data_dir / "train.bin")
    np.asarray(val_ids, dtype=np.uint16).tofile(data_dir / "val.bin")
    meta = {
        "vocab_size": tokenizer.vocab_size,
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "chars": len(train_text),
        "chars_per_token": len(train_text) / len(train_ids),
    }
    (data_dir / "meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return meta


def _write_config(tmp_path: Path) -> Path:
    config_path = tmp_path / "tiny.toml"
    config_path.write_text(TINY_CONFIG, encoding="utf-8")
    return config_path


def _expected_params(
    vocab_size: int, block_size: int, n_layer: int, n_embd: int
) -> tuple[int, int]:
    non_embedding = n_layer * (12 * n_embd * n_embd + 13 * n_embd) + 2 * n_embd
    total = vocab_size * n_embd + block_size * n_embd + non_embedding
    return total, non_embedding


def test_fit_scaling_law_recovers_known_parameters():
    E, A, alpha = 1.5, 400.0, 0.3
    params = [1e5, 3e5, 1e6, 3e6]
    losses = [E + A * n ** (-alpha) for n in params]

    fit = fit_scaling_law(params, losses)

    assert set(fit) == {"formula", "E", "A", "alpha", "r_squared", "rmse"}
    assert fit["formula"] == FORMULA
    assert fit["E"] == pytest.approx(E, rel=0.01)
    assert fit["A"] == pytest.approx(A, rel=0.01)
    assert fit["alpha"] == pytest.approx(alpha, rel=0.01)
    assert fit["r_squared"] > 0.999
    assert fit["r_squared"] <= 1.0
    assert fit["rmse"] >= 0.0
    assert fit["rmse"] < 0.01


def test_fit_scaling_law_noisy_data_is_finite():
    rng = np.random.default_rng(123)
    params = np.array([1e5, 3e5, 1e6, 3e6, 1e7], dtype=np.float64)
    losses = 1.5 + 400.0 * params ** (-0.3)
    losses = losses + rng.normal(0.0, 0.15, size=losses.shape)

    fit = fit_scaling_law(params.tolist(), losses.tolist())

    for key in ("E", "A", "alpha", "r_squared", "rmse"):
        assert math.isfinite(fit[key]), f"{key} is not finite"
    assert 0.0 <= fit["r_squared"] <= 1.0
    assert fit["rmse"] >= 0.0
    assert 0.02 <= fit["alpha"] <= 0.8


def test_fit_scaling_law_validation():
    with pytest.raises(ValueError):
        fit_scaling_law([1e5], [2.0])
    with pytest.raises(ValueError):
        fit_scaling_law([1e5, 1e6], [2.0])
    with pytest.raises(ValueError):
        fit_scaling_law([0.0, 1e6], [2.0, 1.5])
    with pytest.raises(ValueError):
        fit_scaling_law([1e5, float("nan")], [2.0, 1.5])


def test_predict_loss_matches_formula():
    fit = {"E": 1.5, "A": 400.0, "alpha": 0.3}
    for params in (1e5, 1e6, 3.5e6):
        expected = 1.5 + 400.0 * params ** (-0.3)
        assert predict_loss(fit, params) == pytest.approx(expected)

    fitted = fit_scaling_law(
        [1e5, 3e5, 1e6, 3e6],
        [1.5 + 400.0 * n ** (-0.3) for n in (1e5, 3e5, 1e6, 3e6)],
    )
    expected = fitted["E"] + fitted["A"] * 1e7 ** (-fitted["alpha"])
    assert predict_loss(fitted, 1e7) == pytest.approx(expected)

    with pytest.raises(ValueError):
        predict_loss(fit, 0.0)


def test_run_scaling_end_to_end(tmp_path):
    data_dir = tmp_path / "clean"
    meta = _write_dataset(data_dir)
    config_path = _write_config(tmp_path)
    out_dir = tmp_path / "checkpoints" / "scaling"
    results_path = tmp_path / "reports" / "phase3_scaling_results.json"

    results = run_scaling(
        data_dir=str(data_dir),
        out_dir=str(out_dir),
        results_path=str(results_path),
        config_path=str(config_path),
        max_steps=2,
        device="cpu",
        sizes=TINY_SIZES,
    )

    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == results
    assert set(loaded) == {"config", "runs", "fit", "prediction", "refit_all"}

    config = loaded["config"]
    assert set(config) == {
        "base_config",
        "data_dir",
        "max_steps",
        "batch_size",
        "grad_accum_steps",
        "block_size",
        "tokens_seen",
        "seed",
        "vocab_size",
    }
    assert config["base_config"] == str(config_path)
    assert config["data_dir"] == str(data_dir)
    assert config["max_steps"] == 2
    assert config["batch_size"] == 4
    assert config["grad_accum_steps"] == 1
    assert config["block_size"] == 16
    assert config["tokens_seen"] == 2 * 4 * 1 * 16
    assert config["seed"] == 7
    assert config["vocab_size"] == meta["vocab_size"]

    runs = loaded["runs"]
    assert len(runs) == 3
    assert [run["name"] for run in runs] == ["t1", "t2", "t3"]
    for size, run in zip(TINY_SIZES, runs):
        assert set(run) == RUN_KEYS
        assert run["n_layer"] == size["n_layer"]
        assert run["n_head"] == size["n_head"]
        assert run["n_embd"] == size["n_embd"]
        assert run["fit"] is size["fit"]
        expected_params, expected_non_embedding = _expected_params(
            meta["vocab_size"], 16, size["n_layer"], size["n_embd"]
        )
        assert run["params"] == expected_params
        assert run["non_embedding_params"] == expected_non_embedding
        assert run["train_tokens"] == meta["train_tokens"]
        assert run["val_tokens"] == meta["val_tokens"]
        assert math.isfinite(run["best_val_loss"])
        assert math.isfinite(run["final_val_loss"])
        assert run["final_val_loss"] > 0
        assert run["final_val_perplexity"] == pytest.approx(
            math.exp(run["final_val_loss"])
        )
        assert run["elapsed_s"] >= 0
        assert run["out_dir"] == str(out_dir / size["name"])

        curve = run["eval_curve"]
        assert curve, f"{size['name']} eval_curve is empty"
        assert [row["step"] for row in curve] == [1, 2]
        for row in curve:
            assert set(row) == {"step", "train_loss", "val_loss"}
            assert isinstance(row["step"], int)
            assert isinstance(row["train_loss"], float)
            assert isinstance(row["val_loss"], float)
            assert math.isfinite(row["train_loss"])
            assert math.isfinite(row["val_loss"])
        assert run["final_val_loss"] == curve[-1]["val_loss"]
        assert run["best_val_loss"] == pytest.approx(
            min(row["val_loss"] for row in curve)
        )

        for filename in ("best.pt", "latest.pt", "log.csv"):
            assert (out_dir / size["name"] / filename).exists()

    fit = loaded["fit"]
    assert set(fit) == {
        "fit_sizes",
        "formula",
        "E",
        "A",
        "alpha",
        "r_squared",
        "rmse",
        "residuals",
    }
    assert fit["fit_sizes"] == ["t1", "t2"]
    assert fit["formula"] == FORMULA
    for key in ("E", "A", "alpha", "r_squared", "rmse"):
        assert math.isfinite(fit[key]), f"fit.{key} is not finite"
    assert 0.0 <= fit["r_squared"] <= 1.0
    assert fit["rmse"] >= 0.0
    assert len(fit["residuals"]) == 2
    for run, residual in zip(runs[:2], fit["residuals"]):
        assert set(residual) == {
            "name",
            "params",
            "observed",
            "predicted",
            "residual",
        }
        assert residual["name"] == run["name"]
        assert residual["params"] == run["params"]
        assert residual["observed"] == run["final_val_loss"]
        assert residual["predicted"] == pytest.approx(
            predict_loss(fit, run["params"])
        )
        assert residual["residual"] == pytest.approx(
            residual["observed"] - residual["predicted"]
        )

    prediction = loaded["prediction"]
    assert set(prediction) == {
        "target",
        "params",
        "predicted_val_loss",
        "observed_val_loss",
        "abs_error",
        "rel_error_pct",
        "within_5pct",
    }
    target_run = runs[2]
    assert prediction["target"] == "t3"
    assert prediction["params"] == target_run["params"]
    assert prediction["observed_val_loss"] == target_run["final_val_loss"]
    assert math.isfinite(prediction["predicted_val_loss"])
    assert prediction["abs_error"] == pytest.approx(
        abs(prediction["predicted_val_loss"] - prediction["observed_val_loss"])
    )
    assert prediction["rel_error_pct"] == pytest.approx(
        100.0 * prediction["abs_error"] / prediction["observed_val_loss"]
    )
    assert isinstance(prediction["within_5pct"], bool)
    assert prediction["within_5pct"] == (prediction["rel_error_pct"] <= 5.0)

    refit = loaded["refit_all"]
    assert set(refit) == {"formula", "E", "A", "alpha", "r_squared", "rmse"}
    assert refit["formula"] == FORMULA
    for key in ("E", "A", "alpha", "r_squared", "rmse"):
        assert math.isfinite(refit[key]), f"refit_all.{key} is not finite"
    assert 0.0 <= refit["r_squared"] <= 1.0
    expected_refit = fit_scaling_law(
        [run["params"] for run in runs],
        [run["final_val_loss"] for run in runs],
    )
    for key in ("E", "A", "alpha", "r_squared", "rmse"):
        assert refit[key] == pytest.approx(expected_refit[key])


def test_run_scaling_overrides(tmp_path):
    data_dir = tmp_path / "clean"
    _write_dataset(data_dir)
    config_path = _write_config(tmp_path)
    out_dir = tmp_path / "checkpoints"
    results_path = tmp_path / "results.json"

    results = run_scaling(
        data_dir=str(data_dir),
        out_dir=str(out_dir),
        results_path=str(results_path),
        config_path=str(config_path),
        max_steps=1,
        device="cpu",
        seed=11,
        sizes=TINY_SIZES,
    )

    assert results["config"]["max_steps"] == 1
    assert results["config"]["seed"] == 11
    assert results["config"]["tokens_seen"] == 1 * 4 * 1 * 16
    for run in results["runs"]:
        assert [row["step"] for row in run["eval_curve"]] == [1]


def test_run_scaling_missing_data(tmp_path):
    config_path = _write_config(tmp_path)
    missing_dir = tmp_path / "missing"
    with pytest.raises(FileNotFoundError) as excinfo:
        run_scaling(
            data_dir=str(missing_dir),
            out_dir=str(tmp_path / "ckpt"),
            results_path=str(tmp_path / "results.json"),
            config_path=str(config_path),
            max_steps=1,
            device="cpu",
            sizes=TINY_SIZES,
        )
    message = str(excinfo.value)
    assert "meta.json" in message
    assert "train.bin" in message
    assert "val.bin" in message
    assert "python -m tiny_llm.experiment" in message

    partial_dir = tmp_path / "partial"
    partial_dir.mkdir()
    (partial_dir / "meta.json").write_text(
        json.dumps({"vocab_size": 300}), encoding="utf-8"
    )
    with pytest.raises(FileNotFoundError) as excinfo:
        run_scaling(
            data_dir=str(partial_dir),
            out_dir=str(tmp_path / "ckpt"),
            results_path=str(tmp_path / "results.json"),
            config_path=str(config_path),
            max_steps=1,
            device="cpu",
            sizes=TINY_SIZES,
        )
    message = str(excinfo.value)
    assert "train.bin" in message
    assert "val.bin" in message
    assert "meta.json" not in message
    assert "python -m tiny_llm.experiment" in message


def test_run_scaling_requires_fit_and_holdout(tmp_path):
    data_dir = tmp_path / "clean"
    _write_dataset(data_dir)
    config_path = _write_config(tmp_path)
    with pytest.raises(ValueError) as excinfo:
        run_scaling(
            data_dir=str(data_dir),
            out_dir=str(tmp_path / "ckpt"),
            results_path=str(tmp_path / "results.json"),
            config_path=str(config_path),
            max_steps=1,
            device="cpu",
            sizes=[TINY_SIZES[2]],
        )
    assert "fit=True" in str(excinfo.value)

    with pytest.raises(ValueError) as excinfo:
        run_scaling(
            data_dir=str(data_dir),
            out_dir=str(tmp_path / "ckpt"),
            results_path=str(tmp_path / "results.json"),
            config_path=str(config_path),
            max_steps=1,
            device="cpu",
            sizes=TINY_SIZES[:2],
        )
    assert "fit=False" in str(excinfo.value)


def test_cli_parser_defaults():
    args = build_parser().parse_args([])
    assert args.data_dir == "data/phase2/clean"
    assert args.out_dir == "checkpoints/phase3/scaling"
    assert args.results == "reports/phase3_scaling_results.json"
    assert args.config == "configs/tiny.toml"
    assert args.max_steps == 3000
    assert args.device == "auto"
    assert args.seed is None
    assert args.sizes is None


def test_select_sizes_filters_and_preserves_order():
    assert [size["name"] for size in select_sizes(None)] == [
        "s1",
        "s2",
        "s3",
        "s4",
        "s5",
    ]
    assert [size["name"] for size in select_sizes("s4,s1,s3")] == [
        "s1",
        "s3",
        "s4",
    ]
    assert [size["name"] for size in select_sizes("s5")] == ["s5"]
    assert [size["name"] for size in select_sizes("s2, s2")] == ["s2"]
    assert select_sizes("s1") == [SIZES[0]]
    assert SIZES[4]["fit"] is False

    with pytest.raises(ValueError) as excinfo:
        select_sizes("s1,bogus")
    message = str(excinfo.value)
    assert "bogus" in message
    assert "s1" in message
    assert "s5" in message

    with pytest.raises(ValueError):
        select_sizes("")


def test_cli_unknown_size_error():
    with pytest.raises(SystemExit) as excinfo:
        main(["--sizes", "s1,bogus"])
    message = str(excinfo.value)
    assert "bogus" in message
    assert "available sizes" in message


def test_cli_missing_data_error(tmp_path):
    config_path = _write_config(tmp_path)
    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "--data-dir",
                str(tmp_path / "missing"),
                "--config",
                str(config_path),
                "--max-steps",
                "1",
                "--device",
                "cpu",
            ]
        )
    message = str(excinfo.value)
    assert "meta.json" in message
    assert "python -m tiny_llm.experiment" in message
