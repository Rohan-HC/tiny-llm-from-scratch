from __future__ import annotations

import json
from dataclasses import asdict

import pytest
import torch

from tiny_llm.config import ModelConfig
from tiny_llm.interpret import (
    _build_circuit_summary,
    _parse_heads,
    main,
    run_interpretability,
)
from tiny_llm.model import GPT
from tiny_llm.phase6_report import CHART_FILES
from tiny_llm.tokenizer import BPETokenizer

SENTENCES = [
    "Cat sat on mat.",
    "Dog ran to park.",
    "Bird sang a song.",
    "Fish swam in pond.",
    "Girl read a book.",
    "Boy ate an apple.",
    "Sun rose at dawn.",
    "Moon shone at night.",
]

TOP_LEVEL_KEYS = (
    "config",
    "behavior",
    "heads",
    "attention",
    "patching",
    "ablation",
    "circuit",
)


@pytest.fixture
def assets(tmp_path):
    tokenizer = BPETokenizer.train(" ".join(SENTENCES) * 2, vocab_size=300)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)

    cleaned_dir = tmp_path / "cleaned"
    cleaned_dir.mkdir()
    (cleaned_dir / "val.txt").write_text(
        " ".join(SENTENCES) + "\n", encoding="utf-8"
    )

    cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=32,
        n_layer=2,
        n_head=2,
        n_embd=16,
        dropout=0.0,
        tie_weights=True,
    )
    torch.manual_seed(0)
    model = GPT(cfg)
    model.eval()
    checkpoint = tmp_path / "best.pt"
    torch.save(
        {"model": model.state_dict(), "model_config": asdict(cfg)},
        checkpoint,
    )
    return {
        "tmp_path": tmp_path,
        "checkpoint": checkpoint,
        "tokenizer": tokenizer_path,
        "cleaned_dir": cleaned_dir,
        "cfg": cfg,
    }


def _run(assets, **overrides):
    kwargs = {
        "checkpoint": assets["checkpoint"],
        "tokenizer_path": assets["tokenizer"],
        "cleaned_dir": assets["cleaned_dir"],
        "results_path": assets["tmp_path"] / "phase6_results.json",
        "report_path": assets["tmp_path"] / "phase6.md",
        "chart_dir": assets["tmp_path"] / "charts",
        "device": "cpu",
        "seed": 7,
        "n_sentences": 4,
        "min_tokens": 2,
        "max_tokens": 16,
        "render_report": False,
    }
    kwargs.update(overrides)
    return run_interpretability(**kwargs)


def test_run_interpretability_writes_results(assets):
    results_path = assets["tmp_path"] / "nested" / "phase6_results.json"
    results = _run(assets, results_path=results_path)

    assert results_path.is_file()
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    for key in TOP_LEVEL_KEYS:
        assert key in payload

    config = payload["config"]
    assert config["checkpoint"] == str(assets["checkpoint"])
    assert config["tokenizer"] == str(assets["tokenizer"])
    assert config["cleaned_dir"] == str(assets["cleaned_dir"])
    assert config["device"] == "cpu"
    assert config["dtype"] == "float32"
    assert config["seed"] == 7
    assert config["block_size"] == 32
    assert config["n_sentences"] == 4
    assert config["params"] == sum(
        param.numel() for param in GPT(assets["cfg"]).parameters()
    )
    assert config["reproduce"].startswith("python -m tiny_llm.interpret")
    assert "--no-report" in config["reproduce"]
    assert "--n-sentences 4" in config["reproduce"]

    behavior = payload["behavior"]
    for key in (
        "clean_accuracy",
        "corrupt_accuracy",
        "first_copy_accuracy",
        "copying_advantage",
        "clean_ci",
        "corrupt_ci",
        "advantage_ci",
        "n_sentences",
        "records",
    ):
        assert key in behavior
    assert behavior["n_sentences"] == 4
    assert len(behavior["records"]) == 4
    assert behavior["copying_advantage"] == pytest.approx(
        behavior["clean_accuracy"] - behavior["corrupt_accuracy"]
    )

    heads = payload["heads"]
    for key in (
        "prev_token",
        "induction",
        "copy",
        "top_induction",
        "top_prev_token",
        "n_positions",
    ):
        assert key in heads
    assert len(heads["induction"]) == 2
    assert len(heads["induction"][0]) == 2
    assert heads["n_positions"] > 0

    attention = payload["attention"]
    for key in ("heads", "tokens", "lengths", "max_len"):
        assert key in attention
    assert attention["heads"]
    for entry in attention["heads"]:
        assert {"layer", "head", "patterns"} <= set(entry)
        assert entry["patterns"]

    patching = payload["patching"]
    for key in (
        "clean_accuracy",
        "corrupt_accuracy",
        "layers",
        "first_copy",
        "second_copy",
        "corrupt_to_clean",
        "n_sentences",
    ):
        assert key in patching
    assert patching["layers"] == [0, 1]
    assert len(patching["first_copy"]) == 2
    assert len(patching["second_copy"]) == 2

    ablation = payload["ablation"]
    for key in (
        "baseline",
        "single",
        "combined",
        "n_sentences",
        "mode",
        "candidate_heads",
        "control_heads",
    ):
        assert key in ablation
    assert "copying_advantage" in ablation["baseline"]
    assert ablation["single"]
    combined_names = [row["name"] for row in ablation["combined"]]
    assert "candidate set" in combined_names
    assert "control set" in combined_names
    assert "all heads" in combined_names
    assert "random set" in combined_names

    circuit = payload["circuit"]
    for key in ("candidate_heads", "control_heads"):
        pairs = circuit[key]
        assert isinstance(pairs, list)
        for pair in pairs:
            assert isinstance(pair, list)
            assert len(pair) == 2
            assert all(isinstance(value, int) for value in pair)

    top_induction = heads["top_induction"][:2]
    assert circuit["candidate_heads"] == [
        [entry["layer"], entry["head"]] for entry in top_induction
    ]
    ranked = sorted(
        (
            (heads["induction"][layer][head], layer, head)
            for layer in range(2)
            for head in range(2)
        ),
        key=lambda item: (item[0], item[1], item[2]),
    )
    expected_control = []
    for _, layer, head in ranked:
        if [layer, head] in circuit["candidate_heads"]:
            continue
        expected_control.append([layer, head])
        if len(expected_control) == 4:
            break
    assert circuit["control_heads"] == expected_control

    summary = circuit["summary"]
    assert isinstance(summary, str) and summary
    assert "Previous-token heads" in summary
    assert "ablating the candidate set" in summary
    assert "patching the clean first-copy residual" in summary
    assert results["config"]["seed"] == 7


def test_run_interpretability_renders_report_and_charts(assets):
    results_path = assets["tmp_path"] / "phase6_results.json"
    report_path = assets["tmp_path"] / "phase6.md"
    chart_dir = assets["tmp_path"] / "charts"
    _run(
        assets,
        results_path=results_path,
        report_path=report_path,
        chart_dir=chart_dir,
        render_report=True,
    )

    assert results_path.is_file()
    assert report_path.is_file()
    markdown = report_path.read_text(encoding="utf-8")
    assert "# Phase 6 — Interpretability: finding a circuit in a tiny GPT" in markdown
    assert "## Behavior task" in markdown
    assert "## Attention-pattern analysis" in markdown
    assert "## Activation patching" in markdown
    assert "## Ablation" in markdown
    assert "## Circuit explanation" in markdown
    for filename in CHART_FILES.values():
        chart_path = chart_dir / filename
        assert chart_path.is_file(), f"missing chart: {chart_path}"
        assert chart_path.stat().st_size > 0


def test_candidate_and_control_head_overrides(assets):
    results = _run(
        assets,
        candidate_heads=[(0, 0)],
        control_heads=[(0, 1)],
    )
    assert results["circuit"]["candidate_heads"] == [[0, 0]]
    assert results["circuit"]["control_heads"] == [[0, 1]]
    assert results["ablation"]["candidate_heads"] == [[0, 0]]
    assert results["ablation"]["control_heads"] == [[0, 1]]

    single_heads = [row["heads"] for row in results["ablation"]["single"]]
    assert [[0, 0]] in single_heads
    assert [[0, 1]] in single_heads

    attention_pairs = [
        [entry["layer"], entry["head"]]
        for entry in results["attention"]["heads"]
    ]
    assert [0, 0] in attention_pairs
    assert len(attention_pairs) == len({tuple(pair) for pair in attention_pairs})

    assert "--candidate-heads 0:0" in results["config"]["reproduce"]
    assert "--control-heads 0:1" in results["config"]["reproduce"]


def test_invalid_head_override_raises(assets):
    with pytest.raises(ValueError, match="out of range"):
        _run(assets, candidate_heads=[(5, 0)])


def test_main_no_report_writes_json(assets, capsys):
    results_path = assets["tmp_path"] / "cli_results.json"
    report_path = assets["tmp_path"] / "cli_report.md"
    chart_dir = assets["tmp_path"] / "cli_charts"
    exit_code = main(
        [
            "--checkpoint",
            str(assets["checkpoint"]),
            "--tokenizer",
            str(assets["tokenizer"]),
            "--cleaned-dir",
            str(assets["cleaned_dir"]),
            "--results",
            str(results_path),
            "--report",
            str(report_path),
            "--chart-dir",
            str(chart_dir),
            "--device",
            "cpu",
            "--seed",
            "7",
            "--n-sentences",
            "4",
            "--min-tokens",
            "2",
            "--max-tokens",
            "16",
            "--candidate-heads",
            "0:0",
            "--control-heads",
            "0:1",
            "--no-report",
        ]
    )
    assert exit_code == 0
    assert results_path.is_file()
    assert not report_path.exists()
    assert not chart_dir.exists()

    payload = json.loads(results_path.read_text(encoding="utf-8"))
    for key in TOP_LEVEL_KEYS:
        assert key in payload
    assert payload["circuit"]["candidate_heads"] == [[0, 0]]
    assert payload["circuit"]["control_heads"] == [[0, 1]]

    out = capsys.readouterr().out
    assert "Phase 6 interpretability summary" in out
    assert "behavior:" in out
    assert "top induction heads:" in out
    assert "top prev-token heads:" in out
    assert "patching first-copy recovery after block 0:" in out
    assert "ablation advantage:" in out
    assert str(results_path) in out
    assert "--no-report" in out


def test_parse_heads():
    assert _parse_heads("2:3, 3:3") == [(2, 3), (3, 3)]
    assert _parse_heads("0:0") == [(0, 0)]
    for bad in ("", "0", "a:b", "0:1:2", ","):
        with pytest.raises(ValueError):
            _parse_heads(bad)


def test_circuit_summary_handles_missing_results():
    summary = _build_circuit_summary({}, {}, {}, [])
    assert "Previous-token heads none" in summary
    assert "ablation results are unavailable" in summary
    assert "patching results are unavailable" in summary
