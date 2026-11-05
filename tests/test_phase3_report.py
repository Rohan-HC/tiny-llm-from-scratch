from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

from tiny_llm.phase3_report import build_report, main

REQUIRED_HEADINGS = [
    "# Phase 3 — Training craft: scaling law and LoRA fine-tuning",
    "## Scaling law",
    "## LoRA fine-tuning",
    "## What the numbers say",
    "## What failed / caveats",
    "## Next steps",
]


def _eval_curve(final_loss: float) -> list[dict]:
    return [
        {"step": 0, "train_loss": 6.10, "val_loss": 6.20},
        {"step": 200, "train_loss": final_loss + 0.15, "val_loss": final_loss + 0.12},
        {"step": 400, "train_loss": final_loss, "val_loss": final_loss},
    ]


def _scaling_results(hit: bool = True) -> dict:
    run_specs = [
        ("tiny-2L", 2, 2, 64, True, 123_456, 2.5234, 42.3),
        ("small-4L", 4, 4, 128, True, 456_789, 2.2345, 88.1),
        ("medium-6L", 6, 4, 192, True, 940_032, 2.0876, 150.4),
        ("large-8L", 8, 8, 256, True, 1_876_543, 1.9876, 260.7),
        ("xl-10L", 10, 8, 320, False, 3_456_789, 1.9234, 420.5),
    ]
    runs = []
    for name, n_layer, n_head, n_embd, fit, params, loss, elapsed in run_specs:
        runs.append(
            {
                "name": name,
                "n_layer": n_layer,
                "n_head": n_head,
                "n_embd": n_embd,
                "fit": fit,
                "params": params,
                "non_embedding_params": params - 65_536,
                "train_tokens": 1_638_400,
                "val_tokens": 81_920,
                "best_val_loss": loss - 0.002,
                "final_val_loss": loss,
                "final_val_perplexity": round(math.exp(loss), 2),
                "elapsed_s": elapsed,
                "eval_curve": _eval_curve(loss),
                "out_dir": f"checkpoints/phase3/{name}",
            }
        )

    residuals = [
        {
            "name": "tiny-2L",
            "params": 123_456,
            "observed": 2.5234,
            "predicted": 2.5100,
            "residual": 0.0134,
        },
        {
            "name": "small-4L",
            "params": 456_789,
            "observed": 2.2345,
            "predicted": 2.2400,
            "residual": -0.0055,
        },
        {
            "name": "medium-6L",
            "params": 940_032,
            "observed": 2.0876,
            "predicted": 2.0800,
            "residual": 0.0076,
        },
        {
            "name": "large-8L",
            "params": 1_876_543,
            "observed": 1.9876,
            "predicted": 1.9950,
            "residual": -0.0074,
        },
    ]

    observed = 1.9234
    predicted = 1.9500 if hit else 2.1000
    abs_error = abs(predicted - observed)
    rel_error_pct = 100.0 * abs_error / observed
    within_5pct = rel_error_pct <= 5.0

    return {
        "config": {
            "base_config": "configs/tiny.toml",
            "data_dir": "data/phase2/clean",
            "max_steps": 400,
            "batch_size": 16,
            "grad_accum_steps": 2,
            "block_size": 128,
            "tokens_seen": 1_638_400,
            "seed": 1337,
            "vocab_size": 1024,
        },
        "runs": runs,
        "fit": {
            "fit_sizes": ["tiny-2L", "small-4L", "medium-6L", "large-8L"],
            "formula": "L(N) = E + A * N^(-alpha)",
            "E": 1.5432,
            "A": 28.4567,
            "alpha": 0.342,
            "r_squared": 0.9987,
            "rmse": 0.0123,
            "residuals": residuals,
        },
        "prediction": {
            "target": "xl-10L",
            "params": 3_456_789,
            "predicted_val_loss": predicted,
            "observed_val_loss": observed,
            "abs_error": abs_error,
            "rel_error_pct": rel_error_pct,
            "within_5pct": within_5pct,
        },
        "refit_all": {
            "formula": "L(N) = E + A * N^(-alpha)",
            "E": 1.5012,
            "A": 31.2345,
            "alpha": 0.351,
            "r_squared": 0.9975,
            "rmse": 0.0156,
        },
    }


def _lora_results(beats: bool = True) -> dict:
    baseline_loss = 1.2345
    baseline_ppl = round(math.exp(baseline_loss), 2)
    baseline_acc = 0.42
    if beats:
        lora_acc = 0.785
        lora_loss = 0.9876
        best_step = 250
        curve = [
            (0, 0.42, 1.2345, None),
            (50, 0.55, 1.1200, 1.1000),
            (100, 0.65, 1.0500, 0.9500),
            (150, 0.72, 1.0100, 0.8500),
            (200, 0.76, 0.9900, 0.7800),
            (250, 0.785, 0.9876, 0.7200),
            (300, 0.78, 0.9900, 0.6800),
        ]
    else:
        lora_acc = 0.38
        lora_loss = 1.30
        best_step = 250
        curve = [
            (0, 0.42, 1.2345, None),
            (50, 0.40, 1.2500, 1.2000),
            (100, 0.39, 1.2700, 1.1500),
            (150, 0.38, 1.2900, 1.1200),
            (200, 0.38, 1.3000, 1.1000),
            (250, 0.38, 1.3000, 1.0800),
            (300, 0.37, 1.3100, 1.0500),
        ]
    lora_ppl = round(math.exp(lora_loss), 2)

    long_prompt = (
        "Once upon a time there was a very curious little rabbit named Mia who "
        "loved to hop through the green meadow looking for carrots and friends. "
        "Question: What is the name of the character? Answer:"
    )
    samples = [
        {
            "prompt": (
                "Lily found a red ball.\nShe showed her mother.\n"
                "Question: What is the name of the character? Answer:"
            ),
            "gold": "Lily",
            "baseline_prediction": "Lily",
            "lora_prediction": "Lily",
            "baseline_correct": True,
            "lora_correct": True,
        },
        {
            "prompt": (
                "Tom ran to the park.\nHe threw a stick.\n"
                "Question: What is the name of the character? Answer:"
            ),
            "gold": "Tom",
            "baseline_prediction": "the park",
            "lora_prediction": "Tom" if beats else "Max",
            "baseline_correct": False,
            "lora_correct": beats,
        },
        {
            "prompt": long_prompt,
            "gold": "Mia",
            "baseline_prediction": "Mia",
            "lora_prediction": "Mia",
            "baseline_correct": True,
            "lora_correct": True,
        },
    ]

    return {
        "config": {
            "base_checkpoint": "checkpoints/phase2_clean/ckpt.pt",
            "tokenizer": "data/phase2/clean/tokenizer.json",
            "cleaned_dir": "data/phase2/clean",
            "lora_r": 8,
            "lora_alpha": 16.0,
            "lora_dropout": 0.05,
            "target_modules": ["c_attn", "c_proj"],
            "lr": 0.0003,
            "weight_decay": 0.01,
            "steps": 300,
            "batch_size": 16,
            "eval_interval": 50,
            "seed": 1337,
            "max_new_tokens": 16,
            "device": "cpu",
        },
        "task": {
            "name": "name_extraction",
            "question": "What is the name of the character?",
            "n_train": 2400,
            "n_eval": 600,
            "avg_prompt_tokens": 87.3,
            "avg_target_tokens": 1.2,
            "unique_train_names": 40,
            "unique_eval_names": 40,
            "majority_name": "Lily",
            "majority_baseline_accuracy": 0.125,
        },
        "model": {
            "total_params": 940_032,
            "trainable_params": 24_576,
            "trainable_fraction": 24_576 / 940_032,
        },
        "baseline": {
            "accuracy": baseline_acc,
            "target_loss": baseline_loss,
            "target_perplexity": baseline_ppl,
        },
        "lora": {
            "best_step": best_step,
            "accuracy": lora_acc,
            "target_loss": lora_loss,
            "target_perplexity": lora_ppl,
        },
        "comparison": {
            "accuracy_delta": lora_acc - baseline_acc,
            "accuracy_gain_pct_points": (lora_acc - baseline_acc) * 100.0,
            "loss_delta": lora_loss - baseline_loss,
            "perplexity_ratio": lora_ppl / baseline_ppl,
        },
        "curve": [
            {
                "step": step,
                "eval_accuracy": acc,
                "eval_loss": loss,
                "train_loss": train_loss,
            }
            for step, acc, loss, train_loss in curve
        ],
        "samples": samples,
    }


def _write_fixtures(tmp_path: Path, *, hit: bool = True, beats: bool = True):
    scaling = _scaling_results(hit=hit)
    lora = _lora_results(beats=beats)
    scaling_path = tmp_path / "phase3_scaling_results.json"
    lora_path = tmp_path / "phase3_lora_results.json"
    scaling_path.write_text(json.dumps(scaling, indent=2), encoding="utf-8")
    lora_path.write_text(json.dumps(lora, indent=2), encoding="utf-8")
    return scaling, lora, scaling_path, lora_path


def test_build_report_hit_and_beats(tmp_path):
    scaling, lora, scaling_path, lora_path = _write_fixtures(tmp_path)
    out_path = tmp_path / "reports" / "phase3.md"
    scaling_chart = tmp_path / "reports" / "phase3_scaling.png"
    lora_chart = tmp_path / "reports" / "phase3_lora.png"

    markdown = build_report(
        scaling_path,
        lora_path,
        out_path=out_path,
        scaling_chart_path=scaling_chart,
        lora_chart_path=lora_chart,
    )

    assert out_path.is_file()
    assert out_path.read_text(encoding="utf-8") == markdown
    for heading in REQUIRED_HEADINGS:
        assert heading in markdown

    verdict_line = next(
        line for line in markdown.splitlines() if line.startswith("**Verdict:**")
    )
    assert "R² = 0.9987" in verdict_line
    assert "alpha = 0.342" in verdict_line
    assert "hit the 5% prediction target" in verdict_line
    assert "relative error 1.38%" in verdict_line
    assert "78.5%" in verdict_line
    assert "42.0%" in verdict_line
    assert "+36.5 pp" in verdict_line
    assert "12.5%" in verdict_line
    assert "beat the prompt-only baseline" in verdict_line
    assert "did not beat the prompt-only baseline" not in verdict_line
    assert "above the majority baseline" in verdict_line
    assert "missed the 5% prediction target" not in verdict_line

    assert "4 model sizes" in markdown
    assert "1,638,400" in markdown
    assert "data/phase2/clean" in markdown
    assert "grid search over alpha with linear least squares for A and E" in markdown
    assert "`L(N) = E + A * N^(-alpha)`" in markdown

    assert "| Run | Layers | Heads | Dim | Params | Final val loss | Perplexity | Wall time |" in markdown
    for run in scaling["runs"]:
        name = run["name"] if run["fit"] else f"{run['name']} (held-out)"
        row = (
            f"| {name} | {run['n_layer']} | {run['n_head']} | {run['n_embd']} | "
            f"{run['params']:,} | {run['final_val_loss']:.4f} | "
            f"{run['final_val_perplexity']:.2f} | {run['elapsed_s']:.1f} s |"
        )
        assert row in markdown
    assert "| xl-10L (held-out) |" in markdown

    fit = scaling["fit"]
    for label, value in [
        ("E", f"{fit['E']:.4f}"),
        ("A", f"{fit['A']:.4f}"),
        ("alpha", f"{fit['alpha']:.3f}"),
        ("R²", f"{fit['r_squared']:.4f}"),
        ("RMSE", f"{fit['rmse']:.4f}"),
    ]:
        assert f"| {label} | {value} |" in markdown

    for res in fit["residuals"]:
        row = (
            f"| {res['name']} | {res['params']:,} | {res['observed']:.4f} | "
            f"{res['predicted']:.4f} | {res['residual']:+.4f} |"
        )
        assert row in markdown

    pred = scaling["prediction"]
    pred_row = (
        f"| {pred['target']} | {pred['params']:,} | "
        f"{pred['predicted_val_loss']:.4f} | {pred['observed_val_loss']:.4f} | "
        f"{pred['abs_error']:.4f} | {pred['rel_error_pct']:.2f}% | yes |"
    )
    assert pred_row in markdown

    refit = scaling["refit_all"]
    assert f"E = {refit['E']:.4f}" in markdown
    assert f"A = {refit['A']:.4f}" in markdown
    assert f"alpha = {refit['alpha']:.3f}" in markdown
    assert f"R² = {refit['r_squared']:.4f}" in markdown
    assert f"RMSE = {refit['rmse']:.4f}" in markdown

    assert "![Scaling law](phase3_scaling.png)" in markdown

    assert "Name extraction from TinyStories" in markdown
    assert "Question: What is the name of the character? Answer:" in markdown
    assert "balanced per name" in markdown
    assert "| Train examples | 2,400 |" in markdown
    assert "| Eval examples | 600 |" in markdown
    assert "| Avg prompt tokens | 87.3 |" in markdown
    assert "| Avg target tokens | 1.2 |" in markdown
    assert "| Unique train names | 40 |" in markdown
    assert "| Unique eval names | 40 |" in markdown
    assert "| Majority name | `Lily` |" in markdown
    assert "| Majority baseline accuracy | 12.5% |" in markdown

    assert "| Rank (r) | 8 |" in markdown
    assert "| Alpha | 16 |" in markdown
    assert "| Dropout | 0.05 |" in markdown
    assert "| Target modules | `c_attn`, `c_proj` |" in markdown
    assert "| Trainable params | 24,576 |" in markdown
    assert "| Total params | 940,032 |" in markdown
    assert "| Trainable fraction | 2.61% |" in markdown

    assert "| Base checkpoint | `checkpoints/phase2_clean/ckpt.pt` |" in markdown
    assert "| Learning rate | 0.0003 |" in markdown
    assert "| Weight decay | 0.01 |" in markdown
    assert "| Steps | 300 |" in markdown
    assert "| Batch size | 16 |" in markdown
    assert "| Eval interval | 50 |" in markdown
    assert "| Seed | 1337 |" in markdown

    assert "| Accuracy | 42.0% | 78.5% | +36.5 pp |" in markdown
    assert "| Target loss | 1.2345 | 0.9876 | -0.2469 |" in markdown
    assert "| Target perplexity | 3.44 | 2.68 | -0.76 |" in markdown
    assert "LoRA best checkpoint: step 250." in markdown
    assert "![LoRA training curve](phase3_lora.png)" in markdown

    first_sample = lora["samples"][0]
    escaped_prompt = first_sample["prompt"].replace("\n", "\\n")
    assert (
        f"| {escaped_prompt} | Lily | Lily | Lily | baseline: yes, LoRA: yes |"
        in markdown
    )
    assert (
        "| Tom ran to the park.\\nHe threw a stick.\\n"
        "Question: What is the name of the character? Answer: | Tom | the park | "
        "Tom | baseline: no, LoRA: yes |"
    ) in markdown
    long_prompt = lora["samples"][2]["prompt"]
    assert len(long_prompt) > 100
    truncated = long_prompt[:97] + "..."
    assert f"| {truncated} | Mia | Mia | Mia | baseline: yes, LoRA: yes |" in markdown

    for chart_path in (scaling_chart, lora_chart):
        assert chart_path.is_file()
        assert chart_path.stat().st_size > 0
        assert chart_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    assert "**Scaling fit:** R² = 0.9987 (above the 0.95 target)" in markdown
    assert "alpha = 0.342" in markdown
    assert "relative error 1.38%) — within the 5% target" in markdown
    assert "overpredicted the observed loss" in markdown
    assert "+36.5 pp" in markdown
    assert "+66.0 pp" in markdown
    assert "ratio 0.779" in markdown
    assert "-22.09%" in markdown
    assert "improved." in markdown

    assert "Single seed" in markdown
    assert "Tiny model" in markdown
    assert "940,032 parameters" in markdown
    assert "Small token budget" in markdown
    assert "Simple task" in markdown
    assert "Weak prompt-only baseline" in markdown
    assert "Limited LoRA data" in markdown
    assert "2,400 examples" in markdown
    assert "Scaling prediction missed the 5% target" not in markdown
    assert "LoRA did not beat the prompt-only baseline" not in markdown

    for needle in [
        "Multi-seed runs",
        "Larger models and more tokens",
        "Harder downstream tasks",
        "Instruction-tuned baseline",
        "Merge adapter and benchmark inference",
    ]:
        assert needle in markdown

    assert "TBD" not in markdown


def test_build_report_miss_and_no_beat(tmp_path):
    scaling, lora, scaling_path, lora_path = _write_fixtures(
        tmp_path, hit=False, beats=False
    )
    out_path = tmp_path / "reports" / "phase3.md"
    scaling_chart = tmp_path / "reports" / "phase3_scaling.png"
    lora_chart = tmp_path / "reports" / "phase3_lora.png"

    markdown = build_report(
        scaling_path,
        lora_path,
        out_path=out_path,
        scaling_chart_path=scaling_chart,
        lora_chart_path=lora_chart,
    )

    verdict_line = next(
        line for line in markdown.splitlines() if line.startswith("**Verdict:**")
    )
    assert "R² = 0.9987" in verdict_line
    assert "alpha = 0.342" in verdict_line
    assert "missed the 5% prediction target" in verdict_line
    assert "relative error 9.18%" in verdict_line
    assert "hit the 5% prediction target" not in verdict_line
    assert "38.0%" in verdict_line
    assert "42.0%" in verdict_line
    assert "-4.0 pp" in verdict_line
    assert "did not beat the prompt-only baseline" in verdict_line
    assert " — beat the prompt-only baseline" not in verdict_line
    assert "above the majority baseline" in verdict_line

    pred = scaling["prediction"]
    assert pred["within_5pct"] is False
    pred_row = (
        f"| {pred['target']} | {pred['params']:,} | "
        f"{pred['predicted_val_loss']:.4f} | {pred['observed_val_loss']:.4f} | "
        f"{pred['abs_error']:.4f} | {pred['rel_error_pct']:.2f}% | no |"
    )
    assert pred_row in markdown

    assert "| Accuracy | 42.0% | 38.0% | -4.0 pp |" in markdown
    assert "| Target loss | 1.2345 | 1.3000 | +0.0655 |" in markdown
    assert "| Target perplexity | 3.44 | 3.67 | +0.23 |" in markdown

    assert "**Scaling prediction missed the 5% target:**" in markdown
    assert "relative error 9.18%" in markdown
    assert "above the 5% target" in markdown
    assert "**LoRA did not beat the prompt-only baseline:**" in markdown
    assert "-4.0 pp" in markdown
    assert "fine-tuning did not improve on prompting alone" in markdown

    assert "outside the 5% target" in markdown
    assert "overpredicted the observed loss" in markdown
    assert "did not beat the prompt-only baseline" in markdown
    assert "worsened." in markdown
    assert "ratio 1.067" in markdown
    assert "+6.69%" in markdown

    for chart_path in (scaling_chart, lora_chart):
        assert chart_path.is_file()
        assert chart_path.stat().st_size > 0
        assert chart_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize(
    ("missing", "producer"),
    [
        ("scaling", "python -m tiny_llm.scaling"),
        ("lora", "python -m tiny_llm.finetune"),
    ],
)
def test_missing_input_raises_helpful_file_not_found(tmp_path, missing, producer):
    scaling_path = tmp_path / "phase3_scaling_results.json"
    lora_path = tmp_path / "phase3_lora_results.json"
    if missing == "scaling":
        lora_path.write_text(json.dumps(_lora_results()), encoding="utf-8")
        missing_path = scaling_path
    else:
        scaling_path.write_text(json.dumps(_scaling_results()), encoding="utf-8")
        missing_path = lora_path

    with pytest.raises(FileNotFoundError) as excinfo:
        build_report(
            scaling_path,
            lora_path,
            out_path=tmp_path / "out.md",
            scaling_chart_path=tmp_path / "scaling.png",
            lora_chart_path=tmp_path / "lora.png",
        )

    message = str(excinfo.value)
    assert str(missing_path) in message
    assert producer in message


def test_chart_skipped_when_matplotlib_unavailable(tmp_path, monkeypatch):
    _, _, scaling_path, lora_path = _write_fixtures(tmp_path)
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    out_path = tmp_path / "reports" / "phase3.md"
    scaling_chart = tmp_path / "reports" / "phase3_scaling.png"
    lora_chart = tmp_path / "reports" / "phase3_lora.png"

    markdown = build_report(
        scaling_path,
        lora_path,
        out_path=out_path,
        scaling_chart_path=scaling_chart,
        lora_chart_path=lora_chart,
    )

    assert out_path.is_file()
    assert not scaling_chart.exists()
    assert not lora_chart.exists()
    assert "matplotlib" in markdown
    assert "Chart skipped" in markdown
    assert "![Scaling law]" not in markdown
    assert "![LoRA training curve]" not in markdown
    for heading in REQUIRED_HEADINGS:
        assert heading in markdown


def test_cli_writes_outputs_and_prints_paths(tmp_path, capsys):
    _, _, scaling_path, lora_path = _write_fixtures(tmp_path)
    out_path = tmp_path / "reports" / "phase3.md"
    scaling_chart = tmp_path / "reports" / "phase3_scaling.png"
    lora_chart = tmp_path / "reports" / "phase3_lora.png"

    rc = main(
        [
            "--scaling-results",
            str(scaling_path),
            "--lora-results",
            str(lora_path),
            "--out",
            str(out_path),
            "--scaling-chart",
            str(scaling_chart),
            "--lora-chart",
            str(lora_chart),
        ]
    )

    assert rc == 0
    captured = capsys.readouterr()
    assert str(out_path) in captured.out
    assert str(scaling_chart) in captured.out
    assert str(lora_chart) in captured.out
    assert out_path.is_file()
    assert scaling_chart.is_file()
    assert lora_chart.is_file()
    assert "![Scaling law](phase3_scaling.png)" in out_path.read_text(encoding="utf-8")
    assert "![LoRA training curve](phase3_lora.png)" in out_path.read_text(
        encoding="utf-8"
    )
