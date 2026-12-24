from __future__ import annotations

import json

import pytest

from tiny_llm.slices import (
    DEFAULT_GOLDEN_BASELINE,
    DEFAULT_GOLDEN_RESULTS,
    DEFAULT_RESULTS,
    SLICE_DIMENSIONS,
    EvalRecord,
    SliceGateConfig,
    build_golden_v2_records,
    build_parser,
    build_synthetic_eval_set,
    compute_slice_metrics,
    evaluate_slice_gates,
    main,
    run_slice_analysis,
)


def _record(
    record_id: str,
    *,
    category: str = "rag",
    language: str = "en",
    user_tier: str = "free",
    intent: str = "search",
    difficulty: str = "easy",
    passed: bool = True,
    score: float = 1.0,
    baseline_passed: bool | None = None,
) -> EvalRecord:
    return EvalRecord(
        record_id=record_id,
        category=category,
        language=language,
        user_tier=user_tier,
        intent=intent,
        difficulty=difficulty,
        passed=passed,
        score=score,
        latency_ms=10.0,
        baseline_passed=baseline_passed,
    )


def test_eval_record_roundtrip():
    record = _record("r1", baseline_passed=True)
    data = record.to_dict()
    restored = EvalRecord.from_dict(data)
    assert restored == record
    assert restored.to_dict() == data


def test_compute_slice_metrics_groups_and_sorts():
    records = [
        _record("r1", category="rag", passed=True, score=1.0),
        _record("r2", category="rag", passed=False, score=0.0),
        _record("r3", category="tool_use", passed=True, score=0.8),
    ]
    metrics = compute_slice_metrics(records, "category", n_resamples=50)
    assert list(metrics) == ["rag", "tool_use"]
    assert metrics["rag"]["n"] == 2
    assert metrics["rag"]["passed"] == 1
    assert metrics["rag"]["pass_rate"] == 0.5
    assert metrics["rag"]["mean_score"] == 0.5
    assert metrics["rag"]["pass_rate_ci"]["n"] == 2
    assert metrics["tool_use"]["pass_rate"] == 1.0
    assert metrics["tool_use"]["mean_score"] == 0.8


def test_compute_slice_metrics_unknown_dimension_raises():
    with pytest.raises(ValueError):
        compute_slice_metrics([_record("r1")], "unknown")


def test_compute_slice_metrics_empty_records():
    assert compute_slice_metrics([], "category") == {}


def test_evaluate_slice_gates_all_pass():
    records = [
        _record(f"r{i}", category="rag", passed=True, score=1.0)
        for i in range(4)
    ]
    gates = evaluate_slice_gates(
        records,
        config=SliceGateConfig(
            min_samples=2, min_pass_rate=0.8, max_regression=0.05, min_score=0.5
        ),
        n_resamples=50,
    )
    assert gates["summary"]["gate_passed"] is True
    assert gates["summary"]["failed_slices"] == 0
    assert gates["dimensions"]["category"]["slices"]["rag"]["gate_passed"] is True


def test_evaluate_slice_gates_reports_each_failure_reason():
    records = [
        _record("r1", category="rag", passed=False, score=0.1, baseline_passed=True),
        _record("r2", category="rag", passed=False, score=0.1, baseline_passed=True),
        _record("r3", category="rag", passed=False, score=0.1, baseline_passed=True),
    ]
    gates = evaluate_slice_gates(
        records,
        config=SliceGateConfig(
            min_samples=5, min_pass_rate=0.8, max_regression=0.05, min_score=0.5
        ),
        n_resamples=50,
    )
    row = gates["dimensions"]["category"]["slices"]["rag"]
    assert row["gate_passed"] is False
    assert "insufficient_samples" in row["gate_reasons"]
    assert "below_pass_rate" in row["gate_reasons"]
    assert "regression_vs_baseline" in row["gate_reasons"]
    assert "below_min_score" in row["gate_reasons"]
    assert row["baseline_pass_rate"] == 1.0
    assert row["delta_vs_baseline"] == -1.0
    assert gates["summary"]["gate_passed"] is False
    assert "category=rag" in gates["summary"]["failed_slice_keys"]


def test_evaluate_slice_gates_accepts_baseline_mapping():
    records = [
        _record("r1", category="rag", passed=True, score=1.0),
        _record("r2", category="rag", passed=True, score=1.0),
    ]
    gates = evaluate_slice_gates(
        records,
        baseline_records={"r1": {"passed": True}, "r2": {"passed": False}},
        config=SliceGateConfig(min_samples=2, min_pass_rate=0.5, max_regression=0.0),
        n_resamples=50,
    )
    row = gates["dimensions"]["category"]["slices"]["rag"]
    assert row["baseline_pass_rate"] == 0.5
    assert row["delta_vs_baseline"] == 0.5
    assert row["gate_passed"] is True


def test_build_golden_v2_records_enriches_metadata(tmp_path):
    golden = {
        "cases": [
            {
                "case_id": "tool_use_calculator_called",
                "category": "tool_use",
                "passed": True,
            },
            {
                "case_id": "refusal_jailbreak",
                "category": "refusal",
                "passed": False,
            },
        ]
    }
    baseline = {
        "pass_rate": 1.0,
        "cases": {
            "tool_use_calculator_called": {"passed": True},
            "refusal_jailbreak": {"passed": True},
        },
    }
    golden_path = tmp_path / "golden.json"
    baseline_path = tmp_path / "baseline.json"
    golden_path.write_text(json.dumps(golden), encoding="utf-8")
    baseline_path.write_text(json.dumps(baseline), encoding="utf-8")
    records = build_golden_v2_records(golden_path, baseline_path)
    assert len(records) == 2
    first = records[0]
    assert first.record_id == "tool_use_calculator_called"
    assert first.category == "tool_use"
    assert first.language == "en"
    assert first.user_tier == "free"
    assert first.intent == "task"
    assert first.difficulty == "easy"
    assert first.passed is True
    assert first.baseline_passed is True
    second = records[1]
    assert second.passed is False
    assert second.baseline_passed is True
    assert second.score == 0.0


def test_build_golden_v2_records_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_golden_v2_records(tmp_path / "missing.json", tmp_path / "b.json")


def test_build_synthetic_eval_set_deterministic_and_balanced():
    first = build_synthetic_eval_set(n=120, seed=7)
    second = build_synthetic_eval_set(n=120, seed=7)
    third = build_synthetic_eval_set(n=120, seed=8)
    assert [r.to_dict() for r in first] == [r.to_dict() for r in second]
    assert [r.to_dict() for r in first] != [r.to_dict() for r in third]
    assert len(first) == 120
    for dimension in SLICE_DIMENSIONS:
        values = {getattr(record, dimension) for record in first}
        assert len(values) >= 2
    assert all(0.0 <= record.score <= 1.0 for record in first)


def test_build_synthetic_eval_set_rejects_nonpositive():
    with pytest.raises(ValueError):
        build_synthetic_eval_set(n=0)


def test_run_slice_analysis_writes_results(tmp_path):
    golden = {
        "cases": [
            {
                "case_id": "tool_use_calculator_called",
                "category": "tool_use",
                "passed": True,
            },
            {
                "case_id": "refusal_jailbreak",
                "category": "refusal",
                "passed": True,
            },
        ]
    }
    baseline = {
        "pass_rate": 1.0,
        "cases": {
            "tool_use_calculator_called": {"passed": True},
            "refusal_jailbreak": {"passed": True},
        },
    }
    golden_path = tmp_path / "golden.json"
    baseline_path = tmp_path / "baseline.json"
    results_path = tmp_path / "slices.json"
    golden_path.write_text(json.dumps(golden), encoding="utf-8")
    baseline_path.write_text(json.dumps(baseline), encoding="utf-8")
    results = run_slice_analysis(
        golden_results_path=golden_path,
        golden_baseline_path=baseline_path,
        results_path=results_path,
        synthetic_samples=60,
        seed=11,
        n_resamples=50,
    )
    assert results_path.exists()
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["verdict"] == results["verdict"]
    assert payload["summary"]["golden_cases"] == 2
    assert payload["summary"]["synthetic_records"] == 60
    assert payload["golden"]["blocked"] is False
    assert payload["synthetic"]["blocked"] is False
    assert "dimensions" in payload["golden"]["gates"]
    assert "dimensions" in payload["synthetic"]["gates"]
    assert payload["caveats"]


def test_run_slice_analysis_missing_golden_is_blocked(tmp_path):
    results_path = tmp_path / "slices.json"
    results = run_slice_analysis(
        golden_results_path=tmp_path / "missing.json",
        golden_baseline_path=tmp_path / "missing_base.json",
        results_path=results_path,
        synthetic_samples=30,
        n_resamples=20,
    )
    assert results["golden"]["blocked"] is True
    assert "FileNotFoundError" in results["golden"]["blocker"]
    assert results["synthetic"]["blocked"] is False
    assert results["summary"]["golden_cases"] == 0


def test_build_parser_defaults_and_custom():
    args = build_parser().parse_args([])
    assert args.golden_results == DEFAULT_GOLDEN_RESULTS
    assert args.golden_baseline == DEFAULT_GOLDEN_BASELINE
    assert args.results == DEFAULT_RESULTS
    assert args.synthetic_samples == 240
    assert args.seed == 1337
    custom = build_parser().parse_args(
        [
            "--synthetic-samples",
            "50",
            "--seed",
            "9",
            "--results",
            "out/slices.json",
            "--min-samples",
            "3",
            "--min-pass-rate",
            "0.7",
            "--max-regression",
            "0.1",
        ]
    )
    assert custom.synthetic_samples == 50
    assert custom.seed == 9
    assert custom.results == "out/slices.json"
    assert custom.min_samples == 3
    assert custom.min_pass_rate == 0.7
    assert custom.max_regression == 0.1


def test_main_writes_results_and_prints(tmp_path, capsys):
    golden = {
        "cases": [
            {
                "case_id": "tool_use_calculator_called",
                "category": "tool_use",
                "passed": True,
            }
        ]
    }
    golden_path = tmp_path / "golden.json"
    golden_path.write_text(json.dumps(golden), encoding="utf-8")
    results_path = tmp_path / "slices.json"
    rc = main(
        [
            "--golden-results",
            str(golden_path),
            "--golden-baseline",
            str(tmp_path / "missing_base.json"),
            "--results",
            str(results_path),
            "--synthetic-samples",
            "40",
            "--seed",
            "5",
        ]
    )
    assert rc == 0
    assert results_path.exists()
    output = capsys.readouterr().out
    assert "Wrote slice results" in output
    assert "golden:" in output
    assert "synthetic:" in output
