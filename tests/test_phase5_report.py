from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

_MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "src" / "tiny_llm" / "phase5_report.py"
)
_spec = importlib.util.spec_from_file_location("phase5_report", _MODULE_PATH)
phase5_report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(phase5_report)
build_report = phase5_report.build_report
main = phase5_report.main

REQUIRED_HEADINGS = [
    "# Phase 5 — Evals: measuring what the model can and can't do",
    "## Perplexity",
    "## Name-extraction task",
    "## Generation and LLM judge",
    "## Calibration",
    "## Failure taxonomy",
    "## Seed variance",
    "## What failed / caveats",
    "## Next steps",
]

CHART_NAMES = [
    "phase5_calibration.png",
    "phase5_failures.png",
    "phase5_seeds.png",
]


def _seed_summary(values: list[float]) -> dict:
    n = len(values)
    mean = sum(values) / n
    var = sum((value - mean) ** 2 for value in values) / (n - 1) if n > 1 else 0.0
    std = math.sqrt(var)
    half = 1.96 * std / math.sqrt(n) if n > 0 else 0.0
    return {
        "mean": round(mean, 6),
        "std": round(std, 6),
        "ci_low": round(mean - half, 6),
        "ci_high": round(mean + half, 6),
        "n": n,
    }


def _results(hit: bool = True, llm_available: bool | None = None) -> dict:
    if llm_available is None:
        llm_available = hit

    if hit:
        loss = 2.5123
        perplexity = 12.33
        ppl_ci = {
            "estimate": loss,
            "low": 2.4801,
            "high": 2.5445,
            "confidence": 0.95,
            "n": 50,
            "n_resamples": 1000,
        }
        accuracy = 0.963
        accuracy_ci = {
            "estimate": accuracy,
            "low": 0.948,
            "high": 0.975,
            "confidence": 0.95,
            "n": 1000,
            "n_resamples": 1000,
        }
        target_loss = 0.1234
        target_ppl = 1.13
        n_correct = 963
        judge_mean = 3.82
        judge_ci = {
            "estimate": judge_mean,
            "low": 3.60,
            "high": 4.04,
            "confidence": 0.95,
            "n": 4,
            "n_resamples": 1000,
        }
        dimension_means = {"coherence": 3.9, "grammar": 4.2, "creativity": 3.4}
        scores = [4.0, 3.5, 4.0, 3.78]
        next_token_ece = 0.041
        next_token_mce = 0.112
        next_token_top1 = 0.785
        next_token_nll = 2.5123
        task_ece = 0.062
        task_mce = 0.150
        task_accuracy = 0.963
        name_failures = 37
        wrong_name_count = 20
        truncated_count = 12
        empty_count = 5
        gen_failures = 1
        repetition_count = 1
        off_topic_count = 0
        seed_rows = [
            (1337, 12.34, 2.5123, 0.963, 0.041, 3.82),
            (1338, 12.55, 2.5292, 0.951, 0.048, 3.70),
            (1339, 12.20, 2.5014, 0.970, 0.038, 3.90),
        ]
    else:
        loss = 2.8123
        perplexity = 16.65
        ppl_ci = {
            "estimate": perplexity,
            "low": 16.10,
            "high": 17.22,
            "confidence": 0.95,
            "n": 50,
            "n_resamples": 1000,
        }
        accuracy = 0.612
        accuracy_ci = {
            "estimate": accuracy,
            "low": 0.582,
            "high": 0.641,
            "confidence": 0.95,
            "n": 1000,
            "n_resamples": 1000,
        }
        target_loss = 0.9876
        target_ppl = 2.68
        n_correct = 612
        judge_mean = 2.45
        judge_ci = {
            "estimate": judge_mean,
            "low": 2.10,
            "high": 2.80,
            "confidence": 0.95,
            "n": 4,
            "n_resamples": 1000,
        }
        dimension_means = {"coherence": 2.4, "grammar": 2.8, "creativity": 2.1}
        scores = [2.5, 2.0, 2.8, 2.5]
        next_token_ece = 0.125
        next_token_mce = 0.234
        next_token_top1 = 0.642
        next_token_nll = 2.8123
        task_ece = 0.152
        task_mce = 0.280
        task_accuracy = 0.612
        name_failures = 388
        wrong_name_count = 210
        truncated_count = 120
        empty_count = 58
        gen_failures = 3
        repetition_count = 2
        off_topic_count = 1
        seed_rows = [
            (1337, 16.65, 2.8123, 0.612, 0.125, 2.45),
            (1338, 17.02, 2.8344, 0.598, 0.138, 2.30),
            (1339, 16.31, 2.7919, 0.625, 0.119, 2.60),
        ]

    if llm_available:
        judge = {
            "backend": "llm",
            "llm_available": True,
            "llm_note": "",
            "model": "gpt-4o-mini",
            "n_judged": 4,
        }
        backend = "llm"
    else:
        judge = {
            "backend": "deterministic_rubric",
            "llm_available": False,
            "llm_note": "No LLM API key configured (OPENAI_API_KEY unset)",
            "model": None,
            "n_judged": 4,
        }
        backend = "deterministic_rubric"

    generation_records = [
        {
            "prompt": (
                "Once upon a time there was a little girl named Lily who loved "
                "to play in the garden with her friends."
            ),
            "continuation": (
                "She found a shiny red ball under the big oak tree and showed "
                "it to her mother, who smiled and said it was the best day ever."
            ),
            "seed": 1337,
            "judge": {
                "score": scores[0],
                "dimensions": {"coherence": 4.0, "grammar": 4.5},
                "rationale": (
                    "Coherent story with a clear beginning and end | no "
                    "grammar errors at all."
                ),
                "backend": backend,
            },
        },
        {
            "prompt": "The little dog ran across the yard.",
            "continuation": "He barked at the birds and wagged his tail.",
            "seed": 1337,
            "judge": {
                "score": scores[1],
                "dimensions": {"coherence": 3.5, "grammar": 4.0},
                "rationale": "Simple but consistent continuation.",
                "backend": backend,
            },
        },
        {
            "prompt": "A boy named Max found a map in the attic.",
            "continuation": "He followed the map to a hidden treasure chest.",
            "seed": 1338,
            "judge": {
                "score": scores[2],
                "dimensions": {"coherence": 4.0, "grammar": 4.0},
                "rationale": "Clear plot with a satisfying ending.",
                "backend": backend,
            },
        },
        {
            "prompt": "The princess looked out of the tall tower window.",
            "continuation": "She saw a dragon flying over the mountains.",
            "seed": 1338,
            "judge": {
                "score": scores[3],
                "dimensions": {"coherence": 3.8, "grammar": 4.2},
                "rationale": "Good imagery, slightly abrupt ending.",
                "backend": backend,
            },
        },
    ]

    if hit:
        next_token_bins = [
            {"lo": 0.0, "hi": 0.2, "count": 1000, "accuracy": 0.05, "confidence": 0.12, "gap": -0.07},
            {"lo": 0.2, "hi": 0.4, "count": 4000, "accuracy": 0.25, "confidence": 0.31, "gap": -0.06},
            {"lo": 0.4, "hi": 0.6, "count": 20000, "accuracy": 0.52, "confidence": 0.51, "gap": 0.01},
            {"lo": 0.6, "hi": 0.8, "count": 79800, "accuracy": 0.79, "confidence": 0.72, "gap": 0.07},
            {"lo": 0.8, "hi": 1.0, "count": 100000, "accuracy": 0.93, "confidence": 0.88, "gap": 0.05},
        ]
        task_bins = [
            {"lo": 0.0, "hi": 0.2, "count": 5, "accuracy": 0.0, "confidence": 0.15, "gap": -0.15},
            {"lo": 0.2, "hi": 0.4, "count": 10, "accuracy": 0.2, "confidence": 0.31, "gap": -0.11},
            {"lo": 0.4, "hi": 0.6, "count": 20, "accuracy": 0.5, "confidence": 0.52, "gap": -0.02},
            {"lo": 0.6, "hi": 0.8, "count": 65, "accuracy": 0.72, "confidence": 0.71, "gap": 0.01},
            {"lo": 0.8, "hi": 1.0, "count": 900, "accuracy": 0.985, "confidence": 0.97, "gap": 0.015},
        ]
    else:
        next_token_bins = [
            {"lo": 0.0, "hi": 0.2, "count": 1000, "accuracy": 0.02, "confidence": 0.12, "gap": -0.10},
            {"lo": 0.2, "hi": 0.4, "count": 4000, "accuracy": 0.15, "confidence": 0.31, "gap": -0.16},
            {"lo": 0.4, "hi": 0.6, "count": 20000, "accuracy": 0.40, "confidence": 0.51, "gap": -0.11},
            {"lo": 0.6, "hi": 0.8, "count": 79800, "accuracy": 0.65, "confidence": 0.72, "gap": -0.07},
            {"lo": 0.8, "hi": 1.0, "count": 100000, "accuracy": 0.82, "confidence": 0.88, "gap": -0.06},
        ]
        task_bins = [
            {"lo": 0.0, "hi": 0.2, "count": 50, "accuracy": 0.0, "confidence": 0.15, "gap": -0.15},
            {"lo": 0.2, "hi": 0.4, "count": 100, "accuracy": 0.1, "confidence": 0.31, "gap": -0.21},
            {"lo": 0.4, "hi": 0.6, "count": 150, "accuracy": 0.35, "confidence": 0.52, "gap": -0.17},
            {"lo": 0.6, "hi": 0.8, "count": 200, "accuracy": 0.55, "confidence": 0.71, "gap": -0.16},
            {"lo": 0.8, "hi": 1.0, "count": 500, "accuracy": 0.82, "confidence": 0.88, "gap": -0.06},
        ]

    per_seed = [
        {
            "seed": seed,
            "checkpoint": f"checkpoints/phase5/seed_{seed}/best.pt",
            "perplexity": ppl,
            "loss": loss_value,
            "accuracy": acc,
            "ece": ece,
            "judge_score": judge_value,
        }
        for seed, ppl, loss_value, acc, ece, judge_value in seed_rows
    ]
    summary = {
        "perplexity": _seed_summary([row["perplexity"] for row in per_seed]),
        "accuracy": _seed_summary([row["accuracy"] for row in per_seed]),
        "ece": _seed_summary([row["ece"] for row in per_seed]),
        "judge_score": _seed_summary([row["judge_score"] for row in per_seed]),
    }

    return {
        "config": {
            "checkpoint": "checkpoints/phase2/clean/best.pt",
            "tokenizer": "data/phase2/clean/tokenizer.json",
            "data_dir": "data/phase2/clean",
            "cleaned_dir": "data/cleaned",
            "lora_adapter": "checkpoints/phase3/lora/adapter.pt",
            "device": "cpu",
            "dtype": "float32",
            "seed": 1337,
            "params": 940032,
            "block_size": 128,
            "reproduce": "python -m tiny_llm.eval_suite",
        },
        "perplexity": {
            "loss": loss,
            "perplexity": perplexity,
            "n_tokens": 204800,
            "n_batches": 50,
            "batch_size": 32,
            "block_size": 128,
            "batch_losses": [2.48, 2.51, 2.55],
            "ci": ppl_ci,
        },
        "name_task": {
            "task": {
                "name": "name_extraction",
                "question": "Extract the character's name from the story.",
                "n_train": 4000,
                "n_eval": 1000,
                "majority_baseline_accuracy": 0.25,
                "unique_eval_names": 40,
            },
            "model": {
                "kind": "lora",
                "adapter": "checkpoints/phase3/lora/adapter.pt",
                "trainable_params": 12288,
            },
            "accuracy": accuracy,
            "accuracy_ci": accuracy_ci,
            "target_loss": target_loss,
            "target_perplexity": target_ppl,
            "n_examples": 1000,
            "n_correct": n_correct,
            "majority_baseline_accuracy": 0.25,
            "baseline_accuracy": 0.25,
            "records": [
                {
                    "prompt": "Lily and Tom went to the park.",
                    "answer": "Lily",
                    "prediction": "Lily" if hit else "Tom",
                    "correct": hit,
                    "confidence": 0.96 if hit else 0.61,
                    "target_loss": target_loss,
                    "hit_token_limit": False,
                }
            ],
        },
        "generation": {
            "n_prompts": 4,
            "sampling_seeds": [1337, 1338],
            "max_new_tokens": 64,
            "temperature": 0.8,
            "top_k": 50,
            "top_p": 0.95,
            "records": generation_records,
            "judge_score": {"mean": judge_mean, "ci": judge_ci},
            "dimension_means": dimension_means,
        },
        "judge": judge,
        "calibration": {
            "next_token": {
                "ece": next_token_ece,
                "mce": next_token_mce,
                "n_tokens": 204800,
                "mean_confidence": 0.812,
                "top1_accuracy": next_token_top1,
                "nll": next_token_nll,
                "n_bins": 5,
                "bins": next_token_bins,
            },
            "task": {
                "ece": task_ece,
                "mce": task_mce,
                "n": 1000,
                "mean_confidence": 0.963 if hit else 0.612,
                "accuracy": task_accuracy,
                "n_bins": 5,
                "bins": task_bins,
            },
        },
        "failures": {
            "name_task": {
                "total": 1000,
                "failures": name_failures,
                "failure_rate": name_failures / 1000,
                "categories": [
                    {
                        "name": "wrong_name",
                        "count": wrong_name_count,
                        "rate": wrong_name_count / 1000,
                        "examples": [
                            {
                                "prompt": "Lily and Tom went to the park.",
                                "answer": "Lily",
                                "prediction": "Tom",
                            }
                        ],
                    },
                    {
                        "name": "truncated",
                        "count": truncated_count,
                        "rate": truncated_count / 1000,
                        "examples": [
                            {
                                "prompt": "A very long story about a princess named Rose who lived in a castle far away.",
                                "answer": "Rose",
                                "prediction": "Rose and",
                            }
                        ],
                    },
                    {
                        "name": "empty_output",
                        "count": empty_count,
                        "rate": empty_count / 1000,
                        "examples": [
                            {
                                "prompt": "The boy named Max ran home.",
                                "answer": "Max",
                                "prediction": "",
                            }
                        ],
                    },
                ],
            },
            "generation": {
                "total": 4,
                "failures": gen_failures,
                "failure_rate": gen_failures / 4,
                "categories": [
                    {
                        "name": "repetition",
                        "count": repetition_count,
                        "rate": repetition_count / 4,
                        "examples": [
                            {
                                "prompt": "Once upon a time",
                                "continuation": "a a a a a a a a",
                                "score": 1.5,
                            }
                        ],
                    },
                    {
                        "name": "off_topic",
                        "count": off_topic_count,
                        "rate": off_topic_count / 4,
                        "examples": [],
                    },
                ],
            },
            "combined": {
                "total": 1004,
                "failures": name_failures + gen_failures,
                "failure_rate": (name_failures + gen_failures) / 1004,
                "categories": [
                    {
                        "name": "wrong_name",
                        "count": wrong_name_count,
                        "rate": wrong_name_count / 1004,
                        "examples": [],
                    }
                ],
            },
        },
        "seed_sweep": {
            "seeds": [1337, 1338, 1339],
            "max_steps": 2000,
            "per_seed": per_seed,
            "summary": summary,
        },
    }


def _write_fixture(tmp_path: Path, results: dict) -> Path:
    results_path = tmp_path / "phase5_results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results_path


def _assert_png(path: Path) -> None:
    assert path.is_file()
    assert path.stat().st_size > 0
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def _stub_charts(monkeypatch) -> None:
    for name in [
        "_render_calibration_chart",
        "_render_failures_chart",
        "_render_seeds_chart",
    ]:
        monkeypatch.setattr(phase5_report, name, lambda *args, **kwargs: True)


def _verdict_line(markdown: str) -> str:
    return next(
        line for line in markdown.splitlines() if line.startswith("**Verdict:**")
    )


def test_build_report_hit_case(tmp_path, monkeypatch):
    _stub_charts(monkeypatch)
    results = _results(hit=True)
    results_path = _write_fixture(tmp_path, results)
    out_path = tmp_path / "reports" / "phase5.md"
    chart_dir = tmp_path / "reports"

    markdown = build_report(
        results_path, out_path=out_path, chart_dir=chart_dir
    )

    assert out_path.is_file()
    assert out_path.read_text(encoding="utf-8") == markdown
    for heading in REQUIRED_HEADINGS:
        assert heading in markdown

    verdict = _verdict_line(markdown)
    assert "perplexity 12.33 (95% CI 11.94–12.74)" in verdict
    assert (
        "name-extraction accuracy 96.3% (95% CI 94.8%–97.5%) vs 25.0% "
        "majority baseline" in verdict
    )
    assert (
        "judge score 3.82/5.00 (95% CI 3.60–4.04, judge backend: llm)"
        in verdict
    )
    assert (
        "next-token ECE 0.041 and task ECE 0.062 — within the < 0.1 ECE target"
        in verdict
    )
    assert "top failures: wrong_name (20), truncated (12)" in verdict
    assert (
        "seed sweep (3 seeds): perplexity 12.36 ± 0.18, accuracy 96.1% ± 1.0%, "
        "ECE 0.042 ± 0.005, judge score 3.81 ± 0.10" in verdict
    )
    assert "missed" not in verdict
    assert "LLM judge unavailable" not in verdict

    assert "| Loss (nats/token) | 2.5123 | 2.4801–2.5445 |" in markdown
    assert "| Perplexity | 12.33 | 11.94–12.74 |" in markdown
    assert "| Tokens evaluated | 204,800 | — |" in markdown
    assert "| Batches | 50 (32 × 128) | — |" in markdown

    assert "| Accuracy | 96.3% |" in markdown
    assert "| 95% CI | 94.8%–97.5% |" in markdown
    assert "| Correct / examples | 963 / 1,000 |" in markdown
    assert "| Target loss | 0.1234 |" in markdown
    assert "| Target perplexity | 1.13 |" in markdown
    assert "| Majority baseline accuracy | 25.0% |" in markdown
    assert "| Baseline accuracy | 25.0% |" in markdown
    assert "| Eval examples | 1,000 |" in markdown
    assert "| Train examples | 4,000 |" in markdown
    assert "| Unique eval names | 40 |" in markdown
    assert "**Lift over majority baseline:** +71.3 percentage points." in markdown
    assert (
        "**Model:** kind `lora`, adapter `checkpoints/phase3/lora/adapter.pt`, "
        "12,288 trainable parameters." in markdown
    )

    assert (
        "**Judge backend:** `llm` (model `gpt-4o-mini`), 4 generations judged."
        in markdown
    )
    assert (
        "**Judge score:** 3.82 / 5.00 (95% CI 3.60–4.04, n = 4, "
        "1,000 bootstrap resamples)." in markdown
    )
    assert "| coherence | 3.90 |" in markdown
    assert "| grammar | 4.20 |" in markdown
    assert "| creativity | 3.40 |" in markdown
    assert "| Prompt | Continuation | Score | Rationale |" in markdown
    assert "| 4.00 |" in markdown
    assert "…" in markdown
    assert "\\|" in markdown
    assert "Once upon a time there was a little girl named Lily who loved to play in the garden with her friends." not in markdown

    assert "| ECE | 0.041 |" in markdown
    assert "| MCE | 0.112 |" in markdown
    assert "| Mean confidence | 0.812 |" in markdown
    assert "| Top-1 accuracy | 0.785 |" in markdown
    assert "| NLL | 2.5123 |" in markdown
    assert "| Tokens | 204,800 |" in markdown
    assert "| Bins | 5 |" in markdown
    assert "| ECE | 0.062 |" in markdown
    assert "| MCE | 0.150 |" in markdown
    assert "| Accuracy | 0.963 |" in markdown
    assert "| Examples | 1,000 |" in markdown
    assert "| 1 | 0.00–0.20 | 1,000 | 0.050 | 0.120 | -0.070 |" in markdown
    assert "| 5 | 0.80–1.00 | 900 | 0.985 | 0.970 | +0.015 |" in markdown

    assert (
        "**Failure rates:** Name task: 37 / 1,000 failures (3.7%); "
        "Generation: 1 / 4 failures (25.0%); Combined: 38 / 1,004 failures "
        "(3.8%)." in markdown
    )
    assert (
        "| wrong_name | 20 | 2.0% | prompt: Lily and Tom went to the park. → "
        "answer: Lily (predicted: Tom) |" in markdown
    )
    assert (
        "| repetition | 1 | 25.0% | prompt: Once upon a time → "
        "a a a a a a a a |" in markdown
    )
    assert "| off_topic | 0 | 0.0% | — |" in markdown

    assert (
        "| 1,337 | `checkpoints/phase5/seed_1337/best.pt` | 12.34 | 96.3% | "
        "0.041 | 3.82 |" in markdown
    )
    assert "| Perplexity | 12.36 | 0.18 | 12.16–12.56 | 3 |" in markdown
    assert "| Accuracy | 96.1% | 1.0% | 95.0%–97.2% | 3 |" in markdown
    assert "| ECE | 0.042 | 0.005 | 0.037–0.048 | 3 |" in markdown
    assert "| Judge score | 3.81 | 0.10 | 3.69–3.92 | 3 |" in markdown

    assert (
        "![Calibration reliability diagram](phase5_calibration.png)" in markdown
    )
    assert (
        "![Failure taxonomy category counts](phase5_failures.png)" in markdown
    )
    assert "![Seed variance across seeds](phase5_seeds.png)" in markdown

    assert "**Small sample sizes:**" in markdown
    assert "**Seed sweep budget:**" in markdown
    assert "**Tiny model:**" in markdown
    assert "940,032 parameters" in markdown
    assert "**Single dataset:**" in markdown
    assert "Calibration missed the < 0.1 ECE target" not in markdown
    assert "LLM judge unavailable" not in markdown

    for needle in [
        "Keep calibration honest",
        "Cross-check the LLM judge",
        "More seeds and longer runs",
        "Harder and broader evals",
        "Scale up",
    ]:
        assert needle in markdown
    next_steps = markdown.split("## Next steps", 1)[1]
    bullets = [line for line in next_steps.splitlines() if line.startswith("- ")]
    assert 3 <= len(bullets) <= 5
    assert "TBD" not in markdown


def test_build_report_miss_case_and_rubric_fallback(tmp_path, monkeypatch):
    _stub_charts(monkeypatch)
    results = _results(hit=False)
    results_path = _write_fixture(tmp_path, results)
    out_path = tmp_path / "reports" / "phase5.md"
    chart_dir = tmp_path / "reports"

    markdown = build_report(
        results_path, out_path=out_path, chart_dir=chart_dir
    )

    verdict = _verdict_line(markdown)
    assert "perplexity 16.65 (95% CI 16.10–17.22)" in verdict
    assert (
        "name-extraction accuracy 61.2% (95% CI 58.2%–64.1%) vs 25.0% "
        "majority baseline" in verdict
    )
    assert (
        "judge score 2.45/5.00 (95% CI 2.10–2.80, judge backend: "
        "deterministic_rubric, LLM judge unavailable — deterministic rubric "
        "fallback)" in verdict
    )
    assert (
        "next-token ECE 0.125 and task ECE 0.152 — missed the < 0.1 ECE target"
        in verdict
    )
    assert "top failures: wrong_name (210), truncated (120)" in verdict
    assert (
        "seed sweep (3 seeds): perplexity 16.66 ± 0.36, accuracy 61.2% ± 1.4%, "
        "ECE 0.127 ± 0.010, judge score 2.45 ± 0.15" in verdict
    )
    assert "within the < 0.1 ECE target" not in verdict

    assert "| Loss (nats/token) | 2.8123 | 2.7788–2.8461 |" in markdown
    assert "| Perplexity | 16.65 | 16.10–17.22 |" in markdown
    assert "| Accuracy | 61.2% |" in markdown
    assert "| 95% CI | 58.2%–64.1% |" in markdown
    assert "| Target loss | 0.9876 |" in markdown
    assert "| Target perplexity | 2.68 |" in markdown
    assert "**Lift over majority baseline:** +36.2 percentage points." in markdown

    assert (
        "**Judge backend:** deterministic rubric (`deterministic_rubric`) — the "
        "LLM judge was unavailable: No LLM API key configured "
        "(OPENAI_API_KEY unset). Scores come from the deterministic rubric "
        "fallback rather than an LLM judge." in markdown
    )
    assert (
        "**Judge score:** 2.45 / 5.00 (95% CI 2.10–2.80, n = 4, "
        "1,000 bootstrap resamples)." in markdown
    )

    assert "| ECE | 0.125 |" in markdown
    assert "| ECE | 0.152 |" in markdown
    assert "| 1 | 0.00–0.20 | 1,000 | 0.020 | 0.120 | -0.100 |" in markdown

    assert (
        "**Failure rates:** Name task: 388 / 1,000 failures (38.8%); "
        "Generation: 3 / 4 failures (75.0%); Combined: 391 / 1,004 failures "
        "(38.9%)." in markdown
    )
    assert "| wrong_name | 210 | 21.0% |" in markdown
    assert "| repetition | 2 | 50.0% |" in markdown

    assert "| Perplexity | 16.66 | 0.36 | 16.26–17.06 | 3 |" in markdown
    assert "| Accuracy | 61.2% | 1.4% | 59.6%–62.7% | 3 |" in markdown
    assert "| ECE | 0.127 | 0.010 | 0.116–0.138 | 3 |" in markdown
    assert "| Judge score | 2.45 | 0.15 | 2.28–2.62 | 3 |" in markdown

    assert (
        "**Calibration missed the < 0.1 ECE target:** next-token ECE 0.125, "
        "task ECE 0.152 (target < 0.1)." in markdown
    )
    assert (
        "**LLM judge unavailable:** No LLM API key configured "
        "(OPENAI_API_KEY unset). Generation scores come from the deterministic "
        "rubric judge (`deterministic_rubric`)" in markdown
    )
    assert "**Improve calibration:**" in markdown
    assert "**Add an LLM judge:**" in markdown
    assert "TBD" not in markdown


def test_perplexity_ci_scale_detection():
    loss_scale = {
        "loss": 2.5123,
        "perplexity": 12.33,
        "ci": {"estimate": 2.5123, "low": 2.4801, "high": 2.5445},
    }
    ppl_scale = {
        "loss": 2.5123,
        "perplexity": 12.33,
        "ci": {
            "estimate": 12.33,
            "low": math.exp(2.4801),
            "high": math.exp(2.5445),
        },
    }
    from_loss = phase5_report._perplexity_ci(loss_scale)
    from_ppl = phase5_report._perplexity_ci(ppl_scale)
    assert from_loss["ppl_low"] == pytest.approx(from_ppl["ppl_low"])
    assert from_loss["ppl_high"] == pytest.approx(from_ppl["ppl_high"])
    assert from_loss["loss_low"] == pytest.approx(2.4801)
    assert from_loss["loss_high"] == pytest.approx(2.5445)
    assert phase5_report._perplexity_ci({"loss": 2.5, "perplexity": 12.18}) is None


def test_chart_links_relative_when_chart_dir_differs(tmp_path, monkeypatch):
    _stub_charts(monkeypatch)
    results_path = _write_fixture(tmp_path, _results(hit=True))
    out_path = tmp_path / "docs" / "phase5.md"
    chart_dir = tmp_path / "charts"

    markdown = build_report(
        results_path, out_path=out_path, chart_dir=chart_dir
    )

    assert out_path.is_file()
    assert (
        "![Calibration reliability diagram](../charts/phase5_calibration.png)"
        in markdown
    )
    assert (
        "![Failure taxonomy category counts](../charts/phase5_failures.png)"
        in markdown
    )
    assert (
        "![Seed variance across seeds](../charts/phase5_seeds.png)" in markdown
    )


def test_missing_input_raises_helpful_file_not_found(tmp_path):
    missing_path = tmp_path / "phase5_results.json"

    with pytest.raises(FileNotFoundError) as excinfo:
        build_report(
            missing_path,
            out_path=tmp_path / "out.md",
            chart_dir=tmp_path / "charts",
        )

    message = str(excinfo.value)
    assert str(missing_path) in message
    assert "python -m tiny_llm.eval_suite" in message


def test_charts_skipped_when_matplotlib_unavailable(tmp_path, monkeypatch):
    results_path = _write_fixture(tmp_path, _results(hit=True))
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    out_path = tmp_path / "reports" / "phase5.md"
    chart_dir = tmp_path / "reports"

    markdown = build_report(
        results_path, out_path=out_path, chart_dir=chart_dir
    )

    assert out_path.is_file()
    assert "matplotlib" in markdown
    assert "Charts skipped" in markdown
    assert "![" not in markdown
    for heading in REQUIRED_HEADINGS:
        assert heading in markdown
    for name in CHART_NAMES:
        assert not (chart_dir / name).exists()


def test_missing_optional_blocks_render_placeholders(tmp_path, monkeypatch):
    _stub_charts(monkeypatch)
    results = _results(hit=True)
    for key in ("generation", "judge", "calibration", "failures", "seed_sweep"):
        results.pop(key)
    results_path = _write_fixture(tmp_path, results)
    out_path = tmp_path / "reports" / "phase5.md"
    chart_dir = tmp_path / "reports"

    markdown = build_report(
        results_path, out_path=out_path, chart_dir=chart_dir
    )

    for heading in REQUIRED_HEADINGS:
        assert heading in markdown
    assert "_No generation results recorded._" in markdown
    assert "_No calibration results recorded._" in markdown
    assert "_No failure taxonomy recorded._" in markdown
    assert "_No seed sweep recorded._" in markdown
    verdict = _verdict_line(markdown)
    assert "judge score not recorded" in verdict
    assert "calibration not recorded" in verdict
    assert "no failure categories recorded" in verdict
    assert "seed sweep not recorded" in verdict
    assert "**Seed sweep budget:** no seed sweep was recorded" in markdown
    assert "TBD" not in markdown


def test_real_charts_render_valid_pngs(tmp_path):
    results = _results(hit=True)
    results_path = _write_fixture(tmp_path, results)
    out_path = tmp_path / "reports" / "phase5.md"
    chart_dir = tmp_path / "reports"

    markdown = build_report(
        results_path, out_path=out_path, chart_dir=chart_dir
    )

    for name in CHART_NAMES:
        _assert_png(chart_dir / name)
    assert (
        "![Calibration reliability diagram](phase5_calibration.png)" in markdown
    )
    assert (
        "![Failure taxonomy category counts](phase5_failures.png)" in markdown
    )
    assert "![Seed variance across seeds](phase5_seeds.png)" in markdown


def test_real_charts_render_with_miss_case_and_partial_data(tmp_path):
    results = _results(hit=False)
    results["seed_sweep"]["per_seed"] = results["seed_sweep"]["per_seed"][:1]
    results["seed_sweep"]["summary"] = {}
    results["calibration"]["task"]["bins"] = []
    results_path = _write_fixture(tmp_path, results)
    out_path = tmp_path / "reports" / "phase5.md"
    chart_dir = tmp_path / "reports"

    markdown = build_report(
        results_path, out_path=out_path, chart_dir=chart_dir
    )

    for name in CHART_NAMES:
        _assert_png(chart_dir / name)
    assert "![Calibration reliability diagram](phase5_calibration.png)" in markdown
    assert "![Seed variance across seeds](phase5_seeds.png)" in markdown


def test_cli_writes_outputs_and_prints_paths(tmp_path, capsys, monkeypatch):
    _stub_charts(monkeypatch)
    results_path = _write_fixture(tmp_path, _results(hit=True))
    out_path = tmp_path / "reports" / "phase5.md"
    chart_dir = tmp_path / "reports"

    rc = main(
        [
            "--results",
            str(results_path),
            "--out",
            str(out_path),
            "--chart-dir",
            str(chart_dir),
        ]
    )

    assert rc == 0
    captured = capsys.readouterr()
    assert str(out_path) in captured.out
    for name in CHART_NAMES:
        assert str(chart_dir / name) in captured.out
    assert out_path.is_file()
    assert (
        "![Calibration reliability diagram](phase5_calibration.png)"
        in out_path.read_text(encoding="utf-8")
    )


def test_cli_no_charts_flag(tmp_path, capsys, monkeypatch):
    _stub_charts(monkeypatch)
    results_path = _write_fixture(tmp_path, _results(hit=True))
    out_path = tmp_path / "reports" / "phase5.md"
    chart_dir = tmp_path / "reports"

    rc = main(
        [
            "--results",
            str(results_path),
            "--out",
            str(out_path),
            "--chart-dir",
            str(chart_dir),
            "--no-charts",
        ]
    )

    assert rc == 0
    captured = capsys.readouterr()
    assert str(out_path) in captured.out
    assert "Skipped chart (--no-charts)" in captured.out
    markdown = out_path.read_text(encoding="utf-8")
    assert "Charts disabled" in markdown
    assert "![" not in markdown
    for name in CHART_NAMES:
        assert not (chart_dir / name).exists()


def test_cli_missing_results_exits_with_error(tmp_path):
    missing_path = tmp_path / "phase5_results.json"

    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "--results",
                str(missing_path),
                "--out",
                str(tmp_path / "out.md"),
                "--chart-dir",
                str(tmp_path / "charts"),
            ]
        )

    assert "missing input file" in str(excinfo.value)
    assert "python -m tiny_llm.eval_suite" in str(excinfo.value)
