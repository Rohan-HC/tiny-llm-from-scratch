from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "src" / "tiny_llm" / "phase6_report.py"
)
_spec = importlib.util.spec_from_file_location("phase6_report", _MODULE_PATH)
phase6_report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(phase6_report)
build_report = phase6_report.build_report
main = phase6_report.main

REQUIRED_HEADINGS = [
    "# Phase 6 — Interpretability: finding a circuit in a tiny GPT",
    "## Behavior task",
    "## Attention-pattern analysis",
    "## Activation patching",
    "## Ablation",
    "## Circuit explanation",
    "## What failed / caveats",
    "## Next steps",
]

CHART_NAMES = [
    "phase6_head_scores.png",
    "phase6_attention.png",
    "phase6_patching.png",
    "phase6_ablation.png",
]


def _ci(estimate: float, low: float, high: float, n: int = 128) -> dict:
    return {
        "estimate": estimate,
        "low": low,
        "high": high,
        "confidence": 0.95,
        "n": n,
        "n_resamples": 2000,
    }


def _make_pattern(kind: str, T: int = 8, weight: float = 0.8) -> list[list[float]]:
    half = T // 2
    matrix = []
    for i in range(T):
        row = [0.0] * T
        if kind == "prev":
            target = i - 1 if i > 0 else 0
        elif kind == "induction":
            if i >= half:
                j = i - half
                target = j + 1 if j + 1 < half else half
            else:
                target = i - 1 if i > 0 else 0
        else:
            if i >= half:
                target = i - half
            else:
                target = i - 1 if i > 0 else 0
        row[target] = weight
        rest = (1.0 - weight) / max(T - 1, 1)
        for k in range(T):
            if k != target:
                row[k] = rest
        matrix.append(row)
    return matrix


def _ablation_row(
    name: str,
    heads: list[list[int]],
    clean: float,
    corrupt: float,
    adv: float,
    delta_clean: float,
    delta_adv: float,
    clean_ci: dict | None = None,
    advantage_ci: dict | None = None,
) -> dict:
    return {
        "name": name,
        "heads": heads,
        "clean_accuracy": clean,
        "corrupt_accuracy": corrupt,
        "copying_advantage": adv,
        "delta_clean": delta_clean,
        "delta_advantage": delta_adv,
        "clean_ci": clean_ci or _ci(clean, round(clean - 0.087, 3), round(clean + 0.087, 3)),
        "advantage_ci": advantage_ci
        or _ci(adv, round(adv - 0.085, 3), round(adv + 0.085, 3)),
    }


def _results(hit: bool = True) -> dict:
    if hit:
        clean, corrupt, first, adv = 0.542, 0.400, 0.512, 0.142
        clean_ci = _ci(clean, 0.453, 0.625)
        corrupt_ci = _ci(corrupt, 0.313, 0.484)
        advantage_ci = _ci(adv, 0.023, 0.261)
        prev_token = [
            [0.02, 0.31, 0.03, 0.29],
            [0.04, 0.05, 0.03, 0.02],
            [0.03, 0.04, 0.02, 0.05],
            [0.03, 0.02, 0.04, 0.05],
        ]
        induction = [
            [0.01, 0.02, 0.01, 0.02],
            [0.03, 0.02, 0.04, 0.03],
            [0.02, 0.03, 0.04, 0.14],
            [0.03, 0.02, 0.05, 0.15],
        ]
        copy = [
            [0.01, 0.05, 0.01, 0.04],
            [0.02, 0.02, 0.03, 0.02],
            [0.02, 0.02, 0.03, 0.06],
            [0.02, 0.02, 0.03, 0.07],
        ]
        top_induction = [
            {"layer": 3, "head": 3, "score": 0.15},
            {"layer": 2, "head": 3, "score": 0.14},
        ]
        top_prev_token = [
            {"layer": 0, "head": 1, "score": 0.31},
            {"layer": 0, "head": 3, "score": 0.29},
        ]
        patching = {
            "clean_accuracy": clean,
            "corrupt_accuracy": corrupt,
            "layers": [0, 1, 2, 3],
            "first_copy": [
                {"layer": 0, "accuracy": 0.498, "recovery": 0.69},
                {"layer": 1, "accuracy": 0.482, "recovery": 0.58},
                {"layer": 2, "accuracy": 0.443, "recovery": 0.30},
                {"layer": 3, "accuracy": 0.380, "recovery": -0.14},
            ],
            "second_copy": [
                {"layer": 0, "accuracy": 0.418, "recovery": 0.13},
                {"layer": 1, "accuracy": 0.420, "recovery": 0.14},
                {"layer": 2, "accuracy": 0.461, "recovery": 0.43},
                {"layer": 3, "accuracy": 0.520, "recovery": 0.85},
            ],
            "corrupt_to_clean": {
                "first_copy": [
                    {"layer": 0, "accuracy": 0.520, "drop": 0.15},
                    {"layer": 1, "accuracy": 0.510, "drop": 0.23},
                    {"layer": 2, "accuracy": 0.470, "drop": 0.51},
                    {"layer": 3, "accuracy": 0.430, "drop": 0.79},
                ],
                "second_copy": [
                    {"layer": 0, "accuracy": 0.535, "drop": 0.05},
                    {"layer": 1, "accuracy": 0.530, "drop": 0.08},
                    {"layer": 2, "accuracy": 0.500, "drop": 0.30},
                    {"layer": 3, "accuracy": 0.450, "drop": 0.65},
                ],
            },
            "n_sentences": 128,
        }
        baseline = {
            "clean_accuracy": clean,
            "corrupt_accuracy": corrupt,
            "copying_advantage": adv,
            "first_copy_accuracy": first,
            "n_sentences": 128,
        }
        single = [
            _ablation_row(
                "L2H3", [[2, 3]], 0.470, 0.380, 0.090, -0.072, -0.052,
                _ci(0.470, 0.383, 0.557), _ci(0.090, 0.005, 0.175),
            ),
            _ablation_row(
                "L3H3", [[3, 3]], 0.460, 0.375, 0.085, -0.082, -0.057,
                _ci(0.460, 0.373, 0.547), _ci(0.085, 0.000, 0.170),
            ),
            _ablation_row(
                "L1H0", [[1, 0]], 0.510, 0.385, 0.125, -0.032, -0.017,
                _ci(0.510, 0.423, 0.597), _ci(0.125, 0.040, 0.210),
            ),
            _ablation_row(
                "L1H1", [[1, 1]], 0.505, 0.380, 0.125, -0.037, -0.017,
                _ci(0.505, 0.418, 0.592), _ci(0.125, 0.040, 0.210),
            ),
            _ablation_row(
                "L2H0", [[2, 0]], 0.515, 0.390, 0.125, -0.027, -0.017,
                _ci(0.515, 0.428, 0.602), _ci(0.125, 0.040, 0.210),
            ),
            _ablation_row(
                "L3H0", [[3, 0]], 0.508, 0.383, 0.125, -0.034, -0.017,
                _ci(0.508, 0.421, 0.595), _ci(0.125, 0.040, 0.210),
            ),
        ]
        combined = [
            _ablation_row(
                "candidate_set", [[2, 3], [3, 3]], 0.445, 0.387, 0.058,
                -0.097, -0.084, _ci(0.445, 0.358, 0.532),
                _ci(0.058, 0.001, 0.115),
            ),
            _ablation_row(
                "control_set", [[1, 0], [1, 1], [2, 0], [3, 0]], 0.520,
                0.405, 0.115, -0.022, -0.027, _ci(0.520, 0.433, 0.607),
                _ci(0.115, 0.060, 0.170),
            ),
            _ablation_row(
                "random_set", [[0, 0], [0, 2], [1, 2], [1, 3]], 0.530,
                0.398, 0.132, -0.012, -0.010, _ci(0.530, 0.443, 0.617),
                _ci(0.132, 0.070, 0.194),
            ),
            _ablation_row(
                "all_heads",
                [[l, h] for l in range(4) for h in range(4)],
                0.210, 0.190, 0.020, -0.332, -0.122,
                _ci(0.210, 0.135, 0.285), _ci(0.020, -0.030, 0.070),
            ),
        ]
        candidate_heads = [[2, 3], [3, 3]]
        control_heads = [[1, 0], [1, 1], [2, 0], [3, 0]]
        summary = (
            "layer-0 previous-token heads feed layers 2–3 induction heads that "
            "copy the token after a token's previous occurrence"
        )
        pattern_weight = 0.8
    else:
        clean, corrupt, first, adv = 0.470, 0.445, 0.460, 0.025
        clean_ci = _ci(clean, 0.380, 0.560)
        corrupt_ci = _ci(corrupt, 0.355, 0.535)
        advantage_ci = _ci(adv, -0.060, 0.110)
        prev_token = [
            [0.02, 0.18, 0.03, 0.16],
            [0.04, 0.05, 0.03, 0.02],
            [0.03, 0.04, 0.02, 0.05],
            [0.03, 0.02, 0.04, 0.05],
        ]
        induction = [
            [0.01, 0.02, 0.01, 0.02],
            [0.03, 0.02, 0.04, 0.03],
            [0.02, 0.03, 0.04, 0.06],
            [0.03, 0.02, 0.05, 0.07],
        ]
        copy = [
            [0.01, 0.03, 0.01, 0.03],
            [0.02, 0.02, 0.03, 0.02],
            [0.02, 0.02, 0.03, 0.04],
            [0.02, 0.02, 0.03, 0.04],
        ]
        top_induction = [
            {"layer": 3, "head": 3, "score": 0.07},
            {"layer": 2, "head": 3, "score": 0.06},
        ]
        top_prev_token = [
            {"layer": 0, "head": 1, "score": 0.18},
            {"layer": 0, "head": 3, "score": 0.16},
        ]
        patching = {
            "clean_accuracy": clean,
            "corrupt_accuracy": corrupt,
            "layers": [0, 1, 2, 3],
            "first_copy": [
                {"layer": 0, "accuracy": 0.452, "recovery": 0.28},
                {"layer": 1, "accuracy": 0.450, "recovery": 0.20},
                {"layer": 2, "accuracy": 0.448, "recovery": 0.12},
                {"layer": 3, "accuracy": 0.445, "recovery": 0.00},
            ],
            "second_copy": [
                {"layer": 0, "accuracy": 0.448, "recovery": 0.12},
                {"layer": 1, "accuracy": 0.450, "recovery": 0.20},
                {"layer": 2, "accuracy": 0.455, "recovery": 0.40},
                {"layer": 3, "accuracy": 0.462, "recovery": 0.68},
            ],
            "corrupt_to_clean": {
                "first_copy": [
                    {"layer": 0, "accuracy": 0.468, "drop": 0.05},
                    {"layer": 1, "accuracy": 0.466, "drop": 0.08},
                    {"layer": 2, "accuracy": 0.464, "drop": 0.12},
                    {"layer": 3, "accuracy": 0.460, "drop": 0.20},
                ],
                "second_copy": [
                    {"layer": 0, "accuracy": 0.469, "drop": 0.02},
                    {"layer": 1, "accuracy": 0.468, "drop": 0.04},
                    {"layer": 2, "accuracy": 0.465, "drop": 0.10},
                    {"layer": 3, "accuracy": 0.461, "drop": 0.25},
                ],
            },
            "n_sentences": 128,
        }
        baseline = {
            "clean_accuracy": clean,
            "corrupt_accuracy": corrupt,
            "copying_advantage": adv,
            "first_copy_accuracy": first,
            "n_sentences": 128,
        }
        single = [
            _ablation_row(
                "L2H3", [[2, 3]], 0.462, 0.440, 0.022, -0.008, -0.003,
                _ci(0.462, 0.372, 0.552), _ci(0.022, -0.050, 0.094),
            ),
            _ablation_row(
                "L3H3", [[3, 3]], 0.460, 0.438, 0.022, -0.010, -0.003,
                _ci(0.460, 0.370, 0.550), _ci(0.022, -0.050, 0.094),
            ),
            _ablation_row(
                "L1H0", [[1, 0]], 0.468, 0.444, 0.024, -0.002, -0.001,
                _ci(0.468, 0.378, 0.558), _ci(0.024, -0.048, 0.096),
            ),
            _ablation_row(
                "L1H1", [[1, 1]], 0.467, 0.443, 0.024, -0.003, -0.001,
                _ci(0.467, 0.377, 0.557), _ci(0.024, -0.048, 0.096),
            ),
        ]
        combined = [
            _ablation_row(
                "candidate_set", [[2, 3], [3, 3]], 0.450, 0.440, 0.010,
                -0.020, -0.015, _ci(0.450, 0.360, 0.540),
                _ci(0.010, -0.040, 0.060),
            ),
            _ablation_row(
                "control_set", [[1, 0], [1, 1]], 0.465, 0.442, 0.023,
                -0.005, -0.002, _ci(0.465, 0.375, 0.555),
                _ci(0.023, -0.030, 0.076),
            ),
            _ablation_row(
                "random_set", [[0, 0], [0, 2]], 0.466, 0.444, 0.022,
                -0.004, -0.003, _ci(0.466, 0.376, 0.556),
                _ci(0.022, -0.032, 0.076),
            ),
            _ablation_row(
                "all_heads",
                [[l, h] for l in range(4) for h in range(4)],
                0.220, 0.215, 0.005, -0.250, -0.020,
                _ci(0.220, 0.145, 0.295), _ci(0.005, -0.040, 0.050),
            ),
        ]
        candidate_heads = [[2, 3], [3, 3]]
        control_heads = [[1, 0], [1, 1]]
        summary = (
            "weak, partial induction-like circuit; the copying advantage is small "
            "and the candidate ablation effect is within noise"
        )
        pattern_weight = 0.35

    return {
        "config": {
            "checkpoint": "checkpoints/phase2/clean/best.pt",
            "tokenizer": "data/phase2/tokenizer.json",
            "cleaned_dir": "data/cleaned",
            "device": "cpu",
            "dtype": "float32",
            "seed": 1337,
            "params": 940032,
            "block_size": 128,
            "n_sentences": 128,
            "reproduce": "python -m tiny_llm.interpret",
        },
        "behavior": {
            "clean_accuracy": clean,
            "corrupt_accuracy": corrupt,
            "first_copy_accuracy": first,
            "copying_advantage": adv,
            "clean_ci": clean_ci,
            "corrupt_ci": corrupt_ci,
            "advantage_ci": advantage_ci,
            "n_sentences": 128,
            "records": [
                {
                    "index": 0,
                    "length": 12,
                    "clean_accuracy": 0.75,
                    "corrupt_accuracy": 0.50,
                    "first_copy_accuracy": 0.60,
                    "advantage": 0.25,
                },
                {
                    "index": 1,
                    "length": 20,
                    "clean_accuracy": 0.50,
                    "corrupt_accuracy": 0.35,
                    "first_copy_accuracy": 0.48,
                    "advantage": 0.15,
                },
            ],
        },
        "heads": {
            "prev_token": prev_token,
            "induction": induction,
            "copy": copy,
            "top_induction": top_induction,
            "top_prev_token": top_prev_token,
            "n_positions": 2560,
        },
        "attention": {
            "heads": [
                {
                    "layer": 2,
                    "head": 3,
                    "patterns": [_make_pattern("induction", weight=pattern_weight)],
                },
                {
                    "layer": 3,
                    "head": 3,
                    "patterns": [_make_pattern("induction", weight=pattern_weight)],
                },
                {
                    "layer": 0,
                    "head": 1,
                    "patterns": [_make_pattern("prev", weight=pattern_weight)],
                },
                {
                    "layer": 0,
                    "head": 3,
                    "patterns": [_make_pattern("prev", weight=pattern_weight)],
                },
            ],
            "tokens": [[1, 2, 3, 4, 1, 2, 3, 4], [5, 6, 7, 8, 5, 6, 7, 8]],
            "lengths": [8, 8],
            "max_len": 8,
        },
        "patching": patching,
        "ablation": {
            "baseline": baseline,
            "single": single,
            "combined": combined,
            "n_sentences": 128,
            "mode": "zero",
            "candidate_heads": candidate_heads,
            "control_heads": control_heads,
        },
        "circuit": {
            "candidate_heads": candidate_heads,
            "control_heads": control_heads,
            "summary": summary,
        },
    }


def _write_fixture(tmp_path: Path, results: dict) -> Path:
    results_path = tmp_path / "phase6_results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results_path


def _assert_png(path: Path) -> None:
    assert path.is_file()
    assert path.stat().st_size > 0
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def _stub_charts(monkeypatch) -> None:
    for name in [
        "_render_head_scores_chart",
        "_render_attention_chart",
        "_render_patching_chart",
        "_render_ablation_chart",
    ]:
        monkeypatch.setattr(phase6_report, name, lambda *args, **kwargs: True)


def _verdict_line(markdown: str) -> str:
    return next(
        line for line in markdown.splitlines() if line.startswith("**Verdict:**")
    )


def test_build_report_hit_case(tmp_path, monkeypatch):
    _stub_charts(monkeypatch)
    results = _results(hit=True)
    results_path = _write_fixture(tmp_path, results)
    out_path = tmp_path / "reports" / "phase6.md"
    chart_dir = tmp_path / "reports"

    markdown = build_report(
        results_path, out_path=out_path, chart_dir=chart_dir
    )

    assert out_path.is_file()
    assert out_path.read_text(encoding="utf-8") == markdown
    for heading in REQUIRED_HEADINGS:
        assert heading in markdown

    verdict = _verdict_line(markdown)
    assert (
        "copying advantage +14.2 pp (95% CI +2.3 to +26.1 pp) on 128 held-out "
        "sentences (clean 54.2% [95% CI 45.3%–62.5%] vs corrupt 40.0% "
        "[95% CI 31.3%–48.4%])" in verdict
    )
    assert (
        "top induction heads L2H3 (0.140), L3H3 (0.150); top previous-token "
        "heads L0H1 (0.310), L0H3 (0.290)" in verdict
    )
    assert (
        "patching the clean residual into the corrupt run at first-copy "
        "positions recovers 0.69 of the gap after block 0; second-copy "
        "patching peaks at 0.85 after block 3" in verdict
    )
    assert (
        "candidate-set ablation cuts copying advantage from +14.2 pp to "
        "+5.8 pp (95% CI +0.1 to +11.5 pp) (Δ -8.4 pp) versus +11.5 pp "
        "(95% CI +6.0 to +17.0 pp) (Δ -2.7 pp) for control heads" in verdict
    )
    assert (
        "circuit: layer-0 previous-token heads feed layers 2–3 induction heads "
        "that copy the token after a token's previous occurrence." in verdict
    )

    assert (
        "**Setup:** checkpoint `checkpoints/phase2/clean/best.pt`, tokenizer "
        "`data/phase2/tokenizer.json`, 940,032 parameters, block size 128, "
        "device `cpu`, dtype `float32`, seed 1,337." in markdown
    )
    assert "| Clean accuracy (`[s][s]`) | 54.2% | 45.3%–62.5% |" in markdown
    assert "| Corrupt accuracy (`[s2][s]`) | 40.0% | 31.3%–48.4% |" in markdown
    assert "| First-copy accuracy | 51.2% | — |" in markdown
    assert (
        "| Copying advantage (clean − corrupt) | +14.2 pp | +2.3 to +26.1 pp |"
        in markdown
    )
    assert "| Sentences | 128 | — |" in markdown

    assert (
        "**Top induction heads:** L2H3 (0.140), L3H3 (0.150). "
        "**Top previous-token heads:** L0H1 (0.310), L0H3 (0.290)." in markdown
    )
    assert "2,560 positions were scored." in markdown
    assert "| L0H1 | 0.310 | 0.020 | 0.050 |" in markdown
    assert "| L1H0 | 0.040 | 0.030 | 0.020 |" in markdown
    assert "| L2H3 | 0.050 | 0.140 | 0.060 |" in markdown
    assert "| L3H3 | 0.050 | 0.150 | 0.070 |" in markdown

    assert (
        "**Baseline:** clean accuracy 54.2%, corrupt accuracy 40.0%, "
        "n = 128 sentences." in markdown
    )
    assert "| 0 | 49.8% | 0.69 | 41.8% | 0.13 | 0.15 | 0.05 |" in markdown
    assert "| 3 | 38.0% | -0.14 | 52.0% | 0.85 | 0.79 | 0.65 |" in markdown
    assert (
        "**Headline:** first-copy patching recovers 0.69 after block 0; "
        "second-copy patching peaks at 0.85 after block 3." in markdown
    )

    assert (
        "**Candidate heads:** L2H3, L3H3. **Control heads:** L1H0, L1H1, "
        "L2H0, L3H0." in markdown
    )
    assert (
        "**Baseline:** clean accuracy 54.2%, corrupt accuracy 40.0%, copying "
        "advantage +14.2 pp, n = 128 sentences." in markdown
    )
    assert "| baseline | — | 54.2% | 40.0% | +14.2 pp | — | — |" in markdown
    assert (
        "| L2H3 | L2H3 | 47.0% | 38.0% | +9.0 pp | -7.2 pp | -5.2 pp |"
        in markdown
    )
    assert (
        "| candidate_set | L2H3, L3H3 | 44.5% | 38.7% | +5.8 pp | -9.7 pp | "
        "-8.4 pp |" in markdown
    )
    assert (
        "| control_set | L1H0, L1H1, L2H0, L3H0 | 52.0% | 40.5% | +11.5 pp | "
        "-2.2 pp | -2.7 pp |" in markdown
    )
    assert (
        "**Candidate vs control:** Candidate ablation leaves copying advantage "
        "+5.8 pp (95% CI +0.1 to +11.5 pp) (Δ -8.4 pp); Control ablation leaves "
        "copying advantage +11.5 pp (95% CI +6.0 to +17.0 pp) (Δ -2.7 pp)."
        in markdown
    )

    assert (
        "**Circuit summary:** layer-0 previous-token heads feed layers 2–3 "
        "induction heads that copy the token after a token's previous occurrence"
        in markdown
    )
    assert (
        "**Stage 1 — previous-token heads in layer 0.** L0H1 (0.310), "
        "L0H3 (0.290) attend from each position to the token immediately before "
        "it." in markdown
    )
    assert (
        "**Stage 2 — induction-like heads in layers 2–3.** L2H3 (0.140), "
        "L3H3 (0.150) attend from a token in the second copy to the token after "
        "its previous occurrence in the first copy and copy that token's value "
        "into the prediction." in markdown
    )
    assert (
        "**Patching evidence.** patching the clean residual into the corrupt run "
        "at first-copy positions recovers 0.69 of the accuracy gap after block 0 "
        "(accuracy 49.8%); patching at second-copy positions peaks at 0.85 after "
        "block 3; in the reverse direction, patching the corrupt residual into "
        "the clean run reduces accuracy by 0.15 of the clean–corrupt gap after "
        "block 0." in markdown
    )
    assert (
        "**Ablation evidence.** zeroing the candidate induction heads "
        "(L2H3, L3H3) reduces clean accuracy from 54.2% to 44.5% "
        "(Δ -9.7 pp) and copying advantage from +14.2 pp to +5.8 pp "
        "(Δ -8.4 pp); control heads (L1H0, L1H1, L2H0, L3H0) leave copying "
        "advantage at +11.5 pp (Δ -2.7 pp)." in markdown
    )
    assert (
        "**Scope.** The effect is modest and partial: the copying advantage is "
        "+14.2 pp" in markdown
    )

    assert (
        "**Modest effect size:** copying advantage is only +14.2 pp "
        "(clean 54.2% vs corrupt 40.0%)" in markdown
    )
    assert "**Natural-text task:**" in markdown
    assert "**Small sample:** 128 held-out sentences" in markdown
    assert (
        "**Single model:** one checkpoint "
        "(`checkpoints/phase2/clean/best.pt`)" in markdown
    )
    assert "**Crude ablation:** `zero` ablation" in markdown
    assert "**Head scores are correlational:**" in markdown
    assert (
        "**Tiny model:** the model is tiny (940,032 parameters) with a block "
        "size of 128" in markdown
    )
    assert "**No true synthetic induction-head circuit:**" in markdown

    assert (
        "![Head scores: induction vs previous-token](phase6_head_scores.png)"
        in markdown
    )
    assert (
        "![Attention patterns for top heads](phase6_attention.png)" in markdown
    )
    assert (
        "![Activation patching recovery](phase6_patching.png)" in markdown
    )
    assert (
        "![Ablation effect on copying advantage](phase6_ablation.png)"
        in markdown
    )

    for needle in [
        "**Synthetic induction task:**",
        "**Sharper causal interventions:**",
        "**More sentences and seeds:**",
        "**Layer-wise patching sweep:**",
        "**Scale up:**",
    ]:
        assert needle in markdown
    next_steps = markdown.split("## Next steps", 1)[1]
    bullets = [line for line in next_steps.splitlines() if line.startswith("- ")]
    assert 3 <= len(bullets) <= 5
    assert "TBD" not in markdown


def test_build_report_miss_case(tmp_path, monkeypatch):
    _stub_charts(monkeypatch)
    results = _results(hit=False)
    results_path = _write_fixture(tmp_path, results)
    out_path = tmp_path / "reports" / "phase6.md"
    chart_dir = tmp_path / "reports"

    markdown = build_report(
        results_path, out_path=out_path, chart_dir=chart_dir
    )

    verdict = _verdict_line(markdown)
    assert (
        "copying advantage +2.5 pp (95% CI -6.0 to +11.0 pp) on 128 held-out "
        "sentences (clean 47.0% [95% CI 38.0%–56.0%] vs corrupt 44.5% "
        "[95% CI 35.5%–53.5%])" in verdict
    )
    assert (
        "top induction heads L2H3 (0.060), L3H3 (0.070); top previous-token "
        "heads L0H1 (0.180), L0H3 (0.160)" in verdict
    )
    assert (
        "patching the clean residual into the corrupt run at first-copy "
        "positions recovers 0.28 of the gap after block 0; second-copy "
        "patching peaks at 0.68 after block 3" in verdict
    )
    assert (
        "candidate-set ablation cuts copying advantage from +2.5 pp to "
        "+1.0 pp (95% CI -4.0 to +6.0 pp) (Δ -1.5 pp) versus +2.3 pp "
        "(95% CI -3.0 to +7.6 pp) (Δ -0.2 pp) for control heads" in verdict
    )
    assert (
        "circuit: weak, partial induction-like circuit; the copying advantage "
        "is small and the candidate ablation effect is within noise." in verdict
    )

    assert (
        "| Copying advantage (clean − corrupt) | +2.5 pp | -6.0 to +11.0 pp |"
        in markdown
    )
    assert "| L0H1 | 0.180 | 0.020 | 0.030 |" in markdown
    assert "| L2H3 | 0.050 | 0.060 | 0.040 |" in markdown
    assert "| 0 | 45.2% | 0.28 | 44.8% | 0.12 | 0.05 | 0.02 |" in markdown
    assert (
        "| candidate_set | L2H3, L3H3 | 45.0% | 44.0% | +1.0 pp | -2.0 pp | "
        "-1.5 pp |" in markdown
    )
    assert (
        "| control_set | L1H0, L1H1 | 46.5% | 44.2% | +2.3 pp | -0.5 pp | "
        "-0.2 pp |" in markdown
    )
    assert (
        "**Candidate vs control:** Candidate ablation leaves copying advantage "
        "+1.0 pp (95% CI -4.0 to +6.0 pp) (Δ -1.5 pp); Control ablation leaves "
        "copying advantage +2.3 pp (95% CI -3.0 to +7.6 pp) (Δ -0.2 pp)."
        in markdown
    )
    assert (
        "**Modest effect size:** copying advantage is only +2.5 pp "
        "(clean 47.0% vs corrupt 44.5%)" in markdown
    )
    assert "TBD" not in markdown


def test_chart_links_relative_when_chart_dir_differs(tmp_path, monkeypatch):
    _stub_charts(monkeypatch)
    results_path = _write_fixture(tmp_path, _results(hit=True))
    out_path = tmp_path / "docs" / "phase6.md"
    chart_dir = tmp_path / "charts"

    markdown = build_report(
        results_path, out_path=out_path, chart_dir=chart_dir
    )

    assert out_path.is_file()
    assert (
        "![Head scores: induction vs previous-token]"
        "(../charts/phase6_head_scores.png)" in markdown
    )
    assert (
        "![Attention patterns for top heads]"
        "(../charts/phase6_attention.png)" in markdown
    )
    assert (
        "![Activation patching recovery](../charts/phase6_patching.png)"
        in markdown
    )
    assert (
        "![Ablation effect on copying advantage]"
        "(../charts/phase6_ablation.png)" in markdown
    )


def test_missing_input_raises_helpful_file_not_found(tmp_path):
    missing_path = tmp_path / "phase6_results.json"

    with pytest.raises(FileNotFoundError) as excinfo:
        build_report(
            missing_path,
            out_path=tmp_path / "out.md",
            chart_dir=tmp_path / "charts",
        )

    message = str(excinfo.value)
    assert str(missing_path) in message
    assert "python -m tiny_llm.interpret" in message


def test_charts_skipped_when_matplotlib_unavailable(tmp_path, monkeypatch):
    results_path = _write_fixture(tmp_path, _results(hit=True))
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    out_path = tmp_path / "reports" / "phase6.md"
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
    for key in ("behavior", "heads", "attention", "patching", "ablation", "circuit", "config"):
        results.pop(key)
    results_path = _write_fixture(tmp_path, results)
    out_path = tmp_path / "reports" / "phase6.md"
    chart_dir = tmp_path / "reports"

    markdown = build_report(
        results_path, out_path=out_path, chart_dir=chart_dir
    )

    for heading in REQUIRED_HEADINGS:
        assert heading in markdown
    assert "_No behavior-task results recorded._" in markdown
    assert "_No attention-pattern results recorded._" in markdown
    assert "_No activation-patching results recorded._" in markdown
    assert "_No ablation results recorded._" in markdown
    assert "_No circuit results recorded._" in markdown
    verdict = _verdict_line(markdown)
    assert "behavior task not recorded" in verdict
    assert "attention-pattern analysis not recorded" in verdict
    assert "patching not recorded" in verdict
    assert "ablation not recorded" in verdict
    assert "circuit statement not recorded" in verdict
    assert "**Modest effect size:**" in markdown
    assert "**Next steps**" not in markdown
    assert "## Next steps" in markdown
    assert "TBD" not in markdown


def test_real_charts_render_valid_pngs(tmp_path):
    results = _results(hit=True)
    results_path = _write_fixture(tmp_path, results)
    out_path = tmp_path / "reports" / "phase6.md"
    chart_dir = tmp_path / "reports"

    markdown = build_report(
        results_path, out_path=out_path, chart_dir=chart_dir
    )

    for name in CHART_NAMES:
        _assert_png(chart_dir / name)
    assert (
        "![Head scores: induction vs previous-token](phase6_head_scores.png)"
        in markdown
    )
    assert (
        "![Attention patterns for top heads](phase6_attention.png)" in markdown
    )
    assert (
        "![Activation patching recovery](phase6_patching.png)" in markdown
    )
    assert (
        "![Ablation effect on copying advantage](phase6_ablation.png)"
        in markdown
    )


def test_real_charts_render_with_miss_case_and_partial_data(tmp_path):
    results = _results(hit=False)
    results["attention"]["heads"] = []
    results["patching"]["corrupt_to_clean"] = {}
    results["ablation"]["single"] = results["ablation"]["single"][:1]
    results["ablation"]["combined"] = results["ablation"]["combined"][:1]
    results_path = _write_fixture(tmp_path, results)
    out_path = tmp_path / "reports" / "phase6.md"
    chart_dir = tmp_path / "reports"

    markdown = build_report(
        results_path, out_path=out_path, chart_dir=chart_dir
    )

    for name in [
        "phase6_head_scores.png",
        "phase6_patching.png",
        "phase6_ablation.png",
    ]:
        _assert_png(chart_dir / name)
    assert not (chart_dir / "phase6_attention.png").exists()
    assert (
        "_Chart skipped: attention-pattern chart data unavailable._" in markdown
    )
    assert (
        "![Head scores: induction vs previous-token](phase6_head_scores.png)"
        in markdown
    )
    assert (
        "![Activation patching recovery](phase6_patching.png)" in markdown
    )
    assert (
        "![Ablation effect on copying advantage](phase6_ablation.png)"
        in markdown
    )
    assert "| 0 | 45.2% | 0.28 | 44.8% | 0.12 | — | — |" in markdown


def test_chart_renderers_return_false_on_empty_data(tmp_path):
    assert (
        phase6_report._render_head_scores_chart({}, tmp_path / "a.png") is False
    )
    assert (
        phase6_report._render_attention_chart({}, {}, tmp_path / "b.png")
        is False
    )
    assert (
        phase6_report._render_patching_chart({}, tmp_path / "c.png") is False
    )
    assert (
        phase6_report._render_ablation_chart({}, tmp_path / "d.png") is False
    )


def test_formatting_helpers():
    assert phase6_report._fmt_acc(0.542) == "54.2%"
    assert phase6_report._fmt_acc(54.2) == "54.2%"
    assert phase6_report._fmt_pp(0.142) == "+14.2 pp"
    assert phase6_report._fmt_pp(-0.084) == "-8.4 pp"
    assert (
        phase6_report._fmt_pp_ci({"low": 0.023, "high": 0.261})
        == "+2.3 to +26.1 pp"
    )
    assert phase6_report._fmt_pp_ci({}) == "—"
    assert (
        phase6_report._fmt_acc_ci({"low": 0.453, "high": 0.625})
        == "45.3%–62.5%"
    )
    assert phase6_report._fmt_acc_ci(None) == "—"
    assert phase6_report._head_label(2, 3) == "L2H3"
    assert phase6_report._heads_label([[2, 3], [3, 3]]) == "L2H3, L3H3"
    assert phase6_report._heads_label([]) == "—"
    assert phase6_report._layers_phrase([0]) == "layer 0"
    assert phase6_report._layers_phrase([2, 3]) == "layers 2–3"
    assert phase6_report._layers_phrase([0, 2]) == "layers 0, 2"
    assert phase6_report._heads_noun([[2, 3]]) == "head"
    assert phase6_report._heads_noun([[2, 3], [3, 3]]) == "heads"


def test_top_heads_falls_back_to_matrices():
    heads = {
        "prev_token": [[0.1, 0.4], [0.2, 0.3]],
        "induction": [[0.05, 0.02], [0.3, 0.1]],
    }
    top_ind = phase6_report._top_heads(
        heads, "top_induction", "induction", limit=2
    )
    assert [entry["label"] for entry in top_ind] == ["L1H0", "L1H1"]
    assert top_ind[0]["score"] == pytest.approx(0.3)
    top_prev = phase6_report._top_heads(
        heads, "top_prev_token", "prev_token", limit=2
    )
    assert [entry["label"] for entry in top_prev] == ["L0H1", "L1H1"]
    assert top_prev[0]["score"] == pytest.approx(0.4)


def test_select_attention_heads_prefers_top_heads_and_dedupes():
    attention = {
        "heads": [
            {"layer": 0, "head": 0, "patterns": []},
            {"layer": 2, "head": 3, "patterns": []},
            {"layer": 3, "head": 3, "patterns": []},
            {"layer": 0, "head": 1, "patterns": []},
        ]
    }
    heads = {
        "top_induction": [{"layer": 2, "head": 3, "score": 0.14}],
        "top_prev_token": [
            {"layer": 2, "head": 3, "score": 0.14},
            {"layer": 0, "head": 1, "score": 0.31},
        ],
    }
    selected = phase6_report._select_attention_heads(
        attention, heads, limit=3
    )
    pairs = [(entry["layer"], entry["head"]) for entry in selected]
    assert pairs == [(2, 3), (0, 1), (0, 0)]


def test_ablation_category():
    cand = {(2, 3), (3, 3)}
    ctrl = {(1, 0), (1, 1)}
    assert (
        phase6_report._ablation_category(
            "candidate_set", [[2, 3], [3, 3]], cand, ctrl
        )
        == "candidate"
    )
    assert (
        phase6_report._ablation_category(
            "control_set", [[1, 0], [1, 1]], cand, ctrl
        )
        == "control"
    )
    assert (
        phase6_report._ablation_category("random_set", [[0, 0]], cand, ctrl)
        == "random"
    )
    assert (
        phase6_report._ablation_category("all_heads", [], cand, ctrl) == "all"
    )
    assert (
        phase6_report._ablation_category("L2H3", [[2, 3]], cand, ctrl)
        == "candidate"
    )
    assert (
        phase6_report._ablation_category("L1H0", [[1, 0]], cand, ctrl)
        == "control"
    )
    assert (
        phase6_report._ablation_category("other", [[0, 0]], cand, ctrl)
        == "other"
    )


def test_build_parser_defaults():
    parser = phase6_report.build_parser()
    args = parser.parse_args([])
    assert args.results == "reports/phase6_results.json"
    assert args.out == "reports/phase6.md"
    assert args.chart_dir == "reports"
    assert args.no_charts is False


def test_cli_writes_outputs_and_prints_paths(tmp_path, capsys, monkeypatch):
    _stub_charts(monkeypatch)
    results_path = _write_fixture(tmp_path, _results(hit=True))
    out_path = tmp_path / "reports" / "phase6.md"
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
        "![Head scores: induction vs previous-token](phase6_head_scores.png)"
        in out_path.read_text(encoding="utf-8")
    )


def test_cli_no_charts_flag(tmp_path, capsys, monkeypatch):
    _stub_charts(monkeypatch)
    results_path = _write_fixture(tmp_path, _results(hit=True))
    out_path = tmp_path / "reports" / "phase6.md"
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
    missing_path = tmp_path / "phase6_results.json"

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
    assert "python -m tiny_llm.interpret" in str(excinfo.value)
