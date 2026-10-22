from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

from tiny_llm.report import build_report, main

REQUIRED_HEADINGS = [
    "# Phase 2 — Data curation: raw vs cleaned TinyStories",
    "## Provenance and licensing",
    "## Method",
    "## Results",
    "## What the numbers say",
    "## What failed / caveats",
    "## Next steps",
]


def _raw_curve() -> list[dict]:
    return [
        {"step": 0, "train_loss": 6.20, "val_loss": 6.30},
        {"step": 200, "train_loss": 4.05, "val_loss": 4.18},
        {"step": 400, "train_loss": 3.52, "val_loss": 3.66},
        {"step": 600, "train_loss": 3.24, "val_loss": 3.38},
        {"step": 800, "train_loss": 3.05, "val_loss": 3.11},
        {"step": 1000, "train_loss": 2.95, "val_loss": 3.12},
    ]


def _clean_curve(worse: bool) -> list[dict]:
    if worse:
        return [
            {"step": 0, "train_loss": 6.20, "val_loss": 6.30},
            {"step": 200, "train_loss": 4.10, "val_loss": 4.24},
            {"step": 400, "train_loss": 3.58, "val_loss": 3.74},
            {"step": 600, "train_loss": 3.30, "val_loss": 3.46},
            {"step": 800, "train_loss": 3.10, "val_loss": 3.19},
            {"step": 1000, "train_loss": 2.88, "val_loss": 3.20},
        ]
    return [
        {"step": 0, "train_loss": 6.20, "val_loss": 6.30},
        {"step": 200, "train_loss": 4.00, "val_loss": 4.12},
        {"step": 400, "train_loss": 3.46, "val_loss": 3.59},
        {"step": 600, "train_loss": 3.18, "val_loss": 3.30},
        {"step": 800, "train_loss": 2.99, "val_loss": 3.06},
        {"step": 1000, "train_loss": 2.90, "val_loss": 3.05},
    ]


def _results(worse: bool = False) -> dict:
    raw_curve = _raw_curve()
    clean_curve = _clean_curve(worse)
    raw_final = raw_curve[-1]["val_loss"]
    clean_final = clean_curve[-1]["val_loss"]
    raw_ppl = round(math.exp(raw_final), 2)
    clean_ppl = round(math.exp(clean_final), 2)
    delta = raw_final - clean_final
    delta_pct = 100.0 * delta / raw_final
    return {
        "config": {
            "config_path": "configs/tiny.toml",
            "model": {
                "vocab_size": 1024,
                "block_size": 128,
                "n_layer": 4,
                "n_head": 4,
                "n_embd": 128,
                "dropout": 0.0,
                "tie_weights": True,
            },
            "train": {
                "data_dir": "data/phase2/raw",
                "out_dir": "checkpoints/phase2_raw",
                "batch_size": 32,
                "grad_accum_steps": 1,
                "max_steps": 1000,
                "eval_interval": 200,
                "eval_iters": 20,
                "learning_rate": 0.003,
                "min_lr": 0.0003,
                "warmup_steps": 50,
                "weight_decay": 0.1,
                "grad_clip": 1.0,
                "seed": 1337,
                "device": "auto",
                "dtype": "auto",
                "log_interval": 10,
            },
        },
        "tokenizer": {
            "vocab_size": 1024,
            "raw_chars_per_token": 3.42,
            "clean_chars_per_token": 3.55,
            "raw_bytes_per_token": 3.466,
            "clean_bytes_per_token": 3.602,
        },
        "runs": {
            "raw": {
                "data_dir": "data/phase2/raw",
                "out_dir": "checkpoints/phase2_raw",
                "train_tokens": 5_800_000,
                "val_tokens": 640_000,
                "train_chars": 19_836_000,
                "best_val_loss": 3.11,
                "best_step": 800,
                "final_val_loss": raw_final,
                "final_val_perplexity": raw_ppl,
                "eval_curve": raw_curve,
                "elapsed_s": 412.3,
            },
            "clean": {
                "data_dir": "data/phase2/clean",
                "out_dir": "checkpoints/phase2_clean",
                "train_tokens": 4_900_000,
                "val_tokens": 640_000,
                "train_chars": 17_395_000,
                "best_val_loss": 3.19 if worse else 3.05,
                "best_step": 800 if worse else 1000,
                "final_val_loss": clean_final,
                "final_val_perplexity": clean_ppl,
                "eval_curve": clean_curve,
                "elapsed_s": 398.7,
            },
        },
        "comparison": {
            "delta_definition": (
                "raw - clean; positive means cleaned data gave lower val loss"
            ),
            "val_loss_delta": delta,
            "val_loss_delta_pct": delta_pct,
            "perplexity_ratio": raw_ppl / clean_ppl,
            "tokens_seen": 4_096_000,
            "eval_batches": 20,
            "eval_tokens": 81_920,
            "same_val_set": True,
            "same_seed": True,
            "same_steps": True,
        },
    }


def _cleaning(zero_drop_stage: bool = False) -> dict:
    stages = [
        {
            "name": "length_filter",
            "input_docs": 19800,
            "dropped": 1200,
            "remaining_docs": 18600,
        },
        {
            "name": "boilerplate_filter",
            "input_docs": 18600,
            "dropped": 300,
            "remaining_docs": 18300,
        },
    ]
    if zero_drop_stage:
        stages.append(
            {
                "name": "language_filter",
                "input_docs": 18300,
                "dropped": 0,
                "remaining_docs": 18300,
            }
        )
    stages.extend(
        [
            {
                "name": "exact_dedup",
                "input_docs": 18300,
                "dropped": 450,
                "remaining_docs": 17850,
            },
            {
                "name": "near_dedup",
                "input_docs": 17850,
                "dropped": 850,
                "remaining_docs": 17000,
            },
        ]
    )
    return {
        "input": "data/raw/tinystories.txt",
        "seed": 1337,
        "val_fraction": 0.1,
        "params": {
            "min_words": 20,
            "max_words": 500,
            "near_dup_threshold": 0.8,
            "shingle_size": 5,
            "num_hashes": 128,
            "bands": 32,
            "rows": 4,
        },
        "split": {"total_docs": 22000, "train_docs": 19800, "val_docs": 2200},
        "stages": stages,
        "near_dedup": {
            "candidate_pairs": 4200,
            "duplicate_pairs": 950,
            "clusters": 310,
            "docs_removed": 850,
        },
        "train": {
            "raw_docs": 19800,
            "raw_chars": 19_836_000,
            "raw_bytes": 20_100_000,
            "clean_docs": 17000,
            "clean_chars": 17_395_000,
            "clean_bytes": 17_650_000,
            "removed_docs": 2800,
            "removed_fraction": 2800 / 19800,
        },
        "val": {"docs": 2200, "chars": 2_188_800, "bytes": 2_215_000},
    }


def _write_fixtures(
    tmp_path: Path, *, worse: bool = False, zero_drop_stage: bool = False
):
    results = _results(worse=worse)
    cleaning = _cleaning(zero_drop_stage=zero_drop_stage)
    results_path = tmp_path / "phase2_results.json"
    cleaning_path = tmp_path / "cleaning_report.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    cleaning_path.write_text(json.dumps(cleaning, indent=2), encoding="utf-8")
    return results, cleaning, results_path, cleaning_path


@pytest.fixture
def no_chart(monkeypatch):
    monkeypatch.setattr(
        "tiny_llm.report._render_chart", lambda results, chart_path: False
    )


def test_build_report_writes_markdown_and_chart(tmp_path):
    results, cleaning, results_path, cleaning_path = _write_fixtures(tmp_path)
    out_path = tmp_path / "reports" / "phase2.md"
    chart_path = tmp_path / "reports" / "phase2_val_curve.png"

    markdown = build_report(
        results_path,
        cleaning_path,
        out_path=out_path,
        chart_path=chart_path,
    )

    assert out_path.is_file()
    assert out_path.read_text(encoding="utf-8") == markdown
    for heading in REQUIRED_HEADINGS:
        assert heading in markdown

    verdict_line = next(
        line for line in markdown.splitlines() if line.startswith("**Verdict:**")
    )
    assert "cleaned TinyStories had the lower held-out validation loss" in verdict_line
    assert "raw TinyStories had the lower" not in verdict_line

    raw = results["runs"]["raw"]
    clean = results["runs"]["clean"]
    tok = results["tokenizer"]
    comp = results["comparison"]
    assert f"{comp['val_loss_delta']:+.4f}" in verdict_line
    assert f"{comp['val_loss_delta_pct']:+.2f}%" in verdict_line
    assert comp["delta_definition"] in markdown
    assert "| Metric | Raw | Cleaned | Delta (raw − clean) |" in markdown
    assert f"{raw['final_val_loss']:.4f}" in markdown
    assert f"{clean['final_val_loss']:.4f}" in markdown
    assert f"{raw['final_val_loss'] - clean['final_val_loss']:+.4f}" in markdown
    assert f"{comp['val_loss_delta']:+.4f}" in markdown
    assert f"{comp['val_loss_delta_pct']:+.2f}%" in markdown
    assert f"{comp['perplexity_ratio']:.3f}" in markdown
    assert f"{raw['final_val_perplexity']:.2f}" in markdown
    assert f"{clean['final_val_perplexity']:.2f}" in markdown
    assert f"{tok['raw_bytes_per_token']:.3f}" in markdown
    assert f"{tok['clean_bytes_per_token']:.3f}" in markdown
    assert f"{cleaning['train']['removed_fraction'] * 100:.2f}%" in markdown
    assert f"{comp['tokens_seen']:,}" in markdown
    assert f"{comp['eval_tokens']:,}" in markdown
    assert f"{raw['elapsed_s']:.1f} s" in markdown
    assert f"{clean['elapsed_s']:.1f} s" in markdown

    for needle in [
        "Ronen Eldan",
        "Yuanzhi Li",
        "arXiv:2305.07759",
        "TinyStoriesV2-GPT4-valid.txt",
        "roneneldan/TinyStories",
        "CDLA-Sharing-1.0",
        "Community Data License Agreement",
        "GPT-4",
        "valid split only",
    ]:
        assert needle in markdown

    for stage in cleaning["stages"]:
        row = (
            f"| {stage['name']} | {stage['input_docs']:,} | "
            f"{stage['dropped']:,} | {stage['remaining_docs']:,} |"
        )
        assert row in markdown
    assert "| min_words | 20 |" in markdown
    assert "| near_dup_threshold | 0.8 |" in markdown

    assert "![Validation loss: raw vs cleaned](phase2_val_curve.png)" in markdown
    assert chart_path.is_file()
    assert chart_path.stat().st_size > 0
    assert chart_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    for raw_point, clean_point in zip(raw["eval_curve"], clean["eval_curve"]):
        assert raw_point["step"] == clean_point["step"]
        row = (
            f"| {raw_point['step']} | {raw_point['val_loss']:.4f} | "
            f"{clean_point['val_loss']:.4f} |"
        )
        assert row in markdown

    assert "TBD" not in markdown


def test_verdict_reports_cleaned_worse_plainly(tmp_path, no_chart):
    results, _, results_path, cleaning_path = _write_fixtures(tmp_path, worse=True)
    markdown = build_report(
        results_path,
        cleaning_path,
        out_path=tmp_path / "phase2.md",
        chart_path=tmp_path / "phase2_val_curve.png",
    )

    verdict_line = next(
        line for line in markdown.splitlines() if line.startswith("**Verdict:**")
    )
    assert "raw TinyStories had the lower held-out validation loss" in verdict_line
    assert "cleaning made held-out loss worse" in verdict_line
    assert "cleaned TinyStories had the lower" not in verdict_line
    assert "final perplexity rose" in verdict_line

    raw = results["runs"]["raw"]
    clean = results["runs"]["clean"]
    delta = raw["final_val_loss"] - clean["final_val_loss"]
    assert delta < 0
    assert f"{delta:+.4f}" in verdict_line


def test_eval_curve_table_aligns_by_step_with_missing_points(tmp_path, no_chart):
    results, _, results_path, cleaning_path = _write_fixtures(tmp_path)
    results["runs"]["raw"]["eval_curve"] = [
        point for point in results["runs"]["raw"]["eval_curve"] if point["step"] != 400
    ]
    results["runs"]["clean"]["eval_curve"].append(
        {"step": 1200, "train_loss": 2.85, "val_loss": 3.04}
    )
    results_path.write_text(json.dumps(results), encoding="utf-8")

    markdown = build_report(
        results_path,
        cleaning_path,
        out_path=tmp_path / "phase2.md",
        chart_path=tmp_path / "phase2_val_curve.png",
    )

    raw_by_step = {
        point["step"]: point["val_loss"]
        for point in results["runs"]["raw"]["eval_curve"]
    }
    clean_by_step = {
        point["step"]: point["val_loss"]
        for point in results["runs"]["clean"]["eval_curve"]
    }
    for step in sorted(set(raw_by_step) | set(clean_by_step)):
        raw_cell = f"{raw_by_step[step]:.4f}" if step in raw_by_step else "—"
        clean_cell = f"{clean_by_step[step]:.4f}" if step in clean_by_step else "—"
        assert f"| {step} | {raw_cell} | {clean_cell} |" in markdown


@pytest.mark.parametrize(
    ("missing", "producer"),
    [
        ("results", "python -m tiny_llm.experiment"),
        ("cleaning", "python -m tiny_llm.clean"),
    ],
)
def test_missing_input_raises_helpful_file_not_found(tmp_path, missing, producer):
    results_path = tmp_path / "phase2_results.json"
    cleaning_path = tmp_path / "cleaning_report.json"
    if missing == "results":
        cleaning_path.write_text(json.dumps(_cleaning()), encoding="utf-8")
        missing_path = results_path
    else:
        results_path.write_text(json.dumps(_results()), encoding="utf-8")
        missing_path = cleaning_path

    with pytest.raises(FileNotFoundError) as excinfo:
        build_report(
            results_path,
            cleaning_path,
            out_path=tmp_path / "out.md",
            chart_path=tmp_path / "out.png",
        )

    message = str(excinfo.value)
    assert str(missing_path) in message
    assert producer in message


def test_caveats_report_zero_drop_stage_and_near_dedup(tmp_path, no_chart):
    _, cleaning, results_path, cleaning_path = _write_fixtures(
        tmp_path, zero_drop_stage=True
    )
    markdown = build_report(
        results_path,
        cleaning_path,
        out_path=tmp_path / "phase2.md",
        chart_path=tmp_path / "phase2_val_curve.png",
    )

    assert "`language_filter`" in markdown
    assert "dropped 0 documents" in markdown

    near_line = next(
        line
        for line in markdown.splitlines()
        if line.startswith("- **Near-duplicate detection:**")
    )
    assert "4,200 candidate pairs" in near_line
    assert "950 duplicate pairs" in near_line
    assert "310 clusters" in near_line
    assert "850 documents" in near_line

    for needle in ["Single seed", "Single corpus", "Raw validation set", "Small model"]:
        assert needle in markdown


def test_compression_worse_wording(tmp_path, no_chart):
    results, _, results_path, cleaning_path = _write_fixtures(tmp_path)
    results["tokenizer"]["clean_bytes_per_token"] = 3.200
    results_path.write_text(json.dumps(results), encoding="utf-8")

    markdown = build_report(
        results_path,
        cleaning_path,
        out_path=tmp_path / "phase2.md",
        chart_path=tmp_path / "phase2_val_curve.png",
    )

    assert "Cleaned text compressed worse" in markdown
    assert "3.200 bytes/token" in markdown


def test_chart_skipped_when_matplotlib_unavailable(tmp_path, monkeypatch):
    _, _, results_path, cleaning_path = _write_fixtures(tmp_path)
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    out_path = tmp_path / "phase2.md"
    chart_path = tmp_path / "phase2_val_curve.png"

    markdown = build_report(
        results_path,
        cleaning_path,
        out_path=out_path,
        chart_path=chart_path,
    )

    assert out_path.is_file()
    assert not chart_path.exists()
    assert "matplotlib" in markdown
    assert "Chart skipped" in markdown
    assert "![Validation loss: raw vs cleaned]" not in markdown


def test_noise_injection_note_rendered(tmp_path, no_chart):
    results, cleaning, results_path, cleaning_path = _write_fixtures(tmp_path)
    cleaning["injected_noise"] = {
        "total": 2487,
        "rate": 0.1,
        "by_type": {
            "exact_duplicate": 746,
            "near_duplicate": 498,
            "boilerplate": 497,
            "truncated": 373,
            "repetitive": 373,
        },
    }
    cleaning_path.write_text(json.dumps(cleaning, indent=2), encoding="utf-8")

    markdown = build_report(
        results_path,
        cleaning_path,
        out_path=tmp_path / "reports" / "phase2.md",
        chart_path=tmp_path / "reports" / "phase2_val_curve.png",
    )

    assert "Noise-injection ablation" in markdown
    assert "2,487 synthetic noise documents" in markdown
    assert "10.0%" in markdown
    assert "raw + injected noise" in markdown


def test_cli_writes_outputs_and_prints_paths(tmp_path, capsys):
    _, _, results_path, cleaning_path = _write_fixtures(tmp_path)
    out_path = tmp_path / "reports" / "phase2.md"
    chart_path = tmp_path / "reports" / "phase2_val_curve.png"

    rc = main(
        [
            "--results",
            str(results_path),
            "--cleaning-report",
            str(cleaning_path),
            "--out",
            str(out_path),
            "--chart",
            str(chart_path),
        ]
    )

    assert rc == 0
    captured = capsys.readouterr()
    assert str(out_path) in captured.out
    assert str(chart_path) in captured.out
    assert out_path.is_file()
    assert chart_path.is_file()
