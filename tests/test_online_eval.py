from __future__ import annotations

import json

import pytest

from tiny_llm.gateway import GenerationResult
from tiny_llm.online_eval import (
    DEFAULT_CHECKPOINT,
    DEFAULT_RESULTS,
    DEFAULT_TOKENIZER,
    CanaryConfig,
    DeterministicWorkloadGenerator,
    RequestOutcome,
    ShadowConfig,
    assign_variant,
    build_parser,
    main,
    run_canary_rollout,
    run_online_eval,
    run_shadow_evaluation,
    score_answer,
)


class FailingGenerator:
    def __init__(self, fail_on: set[int] | None = None) -> None:
        self.calls = 0
        self.fail_on = fail_on or set()

    def generate(self, prompt, max_new_tokens=24, temperature=0.0):
        self.calls += 1
        if self.calls in self.fail_on:
            raise RuntimeError("boom")
        return GenerationResult(
            text="The story about the cat has a clear beginning and a happy ending.",
            prompt_tokens=3,
            completion_tokens=10,
        )


def _workload(n: int = 24) -> list[dict]:
    return [
        {
            "user_id": f"user_{index % 4 + 1}",
            "query": f"What is the story about the cat number {index}?",
            "expected_route": "tiny_model",
        }
        for index in range(n)
    ]


def test_score_answer_returns_quality_and_pass():
    quality, passed = score_answer(
        "What is a cat?",
        "The story about a cat has a clear beginning and a happy ending.",
    )
    assert 1.0 <= quality <= 5.0
    assert passed is True
    low_quality, low_passed = score_answer("What is a cat?", "")
    assert low_quality == 1.0
    assert low_passed is False


def test_deterministic_generator_modes_and_latency():
    baseline = DeterministicWorkloadGenerator("baseline", seed=1)
    candidate = DeterministicWorkloadGenerator("candidate", seed=1)
    degraded = DeterministicWorkloadGenerator("degraded", seed=1)
    prompt = "What is a cat?"
    assert baseline.generate(prompt).text != candidate.generate(prompt).text
    assert baseline.latency_ms_for(prompt) == baseline.latency_ms_for(prompt)
    assert degraded.latency_ms_for(prompt) > baseline.latency_ms_for(prompt)
    with pytest.raises(ValueError):
        DeterministicWorkloadGenerator("unknown")


def test_deterministic_generator_fail_every():
    generator = DeterministicWorkloadGenerator("baseline", fail_every=2)
    generator.generate("one")
    with pytest.raises(RuntimeError):
        generator.generate("two")


def test_assign_variant_deterministic_and_bounds():
    assert assign_variant("req_001", 0.0, 1337) == "baseline"
    assert assign_variant("req_001", 1.0, 1337) == "candidate"
    first = assign_variant("req_001", 0.5, 1337)
    assert first == assign_variant("req_001", 0.5, 1337)
    variants = [
        assign_variant(f"req_{index:03d}", 0.5, 1337) for index in range(200)
    ]
    candidate_share = variants.count("candidate") / len(variants)
    assert 0.35 <= candidate_share <= 0.65


def test_run_shadow_evaluation_promotes_better_candidate():
    workload = _workload(24)
    config = ShadowConfig(num_requests=24, n_resamples=200)
    shadow = run_shadow_evaluation(
        DeterministicWorkloadGenerator("baseline", seed=7),
        DeterministicWorkloadGenerator("candidate", seed=7),
        workload,
        config=config,
    )
    summary = shadow["summary"]
    assert summary["n_requests"] == 24
    assert summary["quality_delta"] > 0.0
    assert summary["quality_delta_ci"]["low"] > 0.0
    assert summary["significant"] is True
    assert summary["recommendation"] == "promote"
    assert summary["wins"] + summary["losses"] + summary["ties"] == 24
    assert len(shadow["paired_records"]) == 24
    assert len(shadow["baseline_outcomes"]) == 24


def test_run_shadow_evaluation_rolls_back_degraded_candidate():
    workload = _workload(24)
    config = ShadowConfig(num_requests=24, n_resamples=200)
    shadow = run_shadow_evaluation(
        DeterministicWorkloadGenerator("baseline", seed=7),
        DeterministicWorkloadGenerator("degraded", seed=7, fail_every=5),
        workload,
        config=config,
    )
    summary = shadow["summary"]
    assert summary["quality_delta"] < 0.0
    assert summary["candidate_error_rate"] > 0.0
    assert summary["recommendation"] == "rollback"


def test_run_shadow_evaluation_records_generator_errors():
    workload = _workload(4)
    config = ShadowConfig(num_requests=4, n_resamples=20)
    shadow = run_shadow_evaluation(
        FailingGenerator(fail_on={1, 3}),
        FailingGenerator(),
        workload,
        config=config,
    )
    assert shadow["baseline"]["error_rate"] == 0.5
    assert shadow["candidate"]["error_rate"] == 0.0
    assert shadow["paired_records"][0]["baseline"]["error"] is True
    assert shadow["paired_records"][0]["baseline"]["quality"] == 1.0


def test_run_canary_rollout_promotes_good_candidate():
    workload = _workload(48)
    shadow = run_shadow_evaluation(
        DeterministicWorkloadGenerator("baseline", seed=7),
        DeterministicWorkloadGenerator("candidate", seed=7),
        workload,
        config=ShadowConfig(num_requests=48, n_resamples=100),
    )
    canary = run_canary_rollout(
        shadow["baseline_outcomes"],
        shadow["candidate_outcomes"],
        workload,
        config=CanaryConfig(seed=7, n_resamples=100),
    )
    assert canary["status"] == "promoted"
    assert canary["stages"][-1]["decision"] == "promote"
    assert canary["stages"][-1]["metrics"]["fraction"] <= 0.5
    assert canary["final_metrics"]["n_candidate"] >= 8
    assert len(canary["stages"][0]["sequential_trace"]) == len(
        canary["stages"][0]["sequential_trace"]
    )


def test_run_canary_rollout_rolls_back_degraded_candidate():
    workload = _workload(48)
    shadow = run_shadow_evaluation(
        DeterministicWorkloadGenerator("baseline", seed=7),
        DeterministicWorkloadGenerator("degraded", seed=7, fail_every=5),
        workload,
        config=ShadowConfig(num_requests=48, n_resamples=100),
    )
    canary = run_canary_rollout(
        shadow["baseline_outcomes"],
        shadow["candidate_outcomes"],
        workload,
        config=CanaryConfig(seed=7, n_resamples=100),
    )
    assert canary["status"] == "rolled_back"
    assert canary["stages"][-1]["decision"] == "rollback"


def test_run_canary_rollout_empty_and_invalid():
    empty = run_canary_rollout([], [], [])
    assert empty["status"] == "inconclusive"
    assert empty["stages"] == []
    with pytest.raises(ValueError):
        run_canary_rollout([], [], _workload(2))


def test_run_online_eval_without_real_model_writes_results(tmp_path):
    results_path = tmp_path / "online.json"
    results = run_online_eval(
        num_requests=48,
        users=4,
        seed=1337,
        results_path=results_path,
        run_real_model=False,
    )
    assert results_path.exists()
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["verdict"] == results["verdict"]
    assert payload["summary"]["simulation_canary_status"] == "promoted"
    assert payload["summary"]["rollback_demo_status"] == "rolled_back"
    assert payload["summary"]["real_model_blocked"] is True
    assert payload["real_model"]["blocked"] is True
    assert "shadow" in payload
    assert "canary" in payload
    assert "rollback_demo" in payload
    assert payload["caveats"]


def test_run_online_eval_with_fake_real_section(tmp_path, monkeypatch):
    import tiny_llm.online_eval as online_eval

    fake_real = {
        "blocked": False,
        "shadow": {
            "summary": {
                "quality_delta": 0.25,
                "quality_delta_ci": {"low": 0.05, "high": 0.45},
            }
        },
        "canary": {"status": "promoted"},
    }
    monkeypatch.setattr(
        online_eval, "_real_model_section", lambda *args, **kwargs: fake_real
    )
    results = run_online_eval(
        num_requests=24,
        users=2,
        seed=3,
        results_path=tmp_path / "online.json",
        run_real_model=True,
        real_num_requests=4,
    )
    assert results["summary"]["real_model_blocked"] is False
    assert results["summary"]["real_model_quality_delta"] == 0.25
    assert results["summary"]["real_model_canary_status"] == "promoted"
    assert "real tiny-model shadow delta +0.25" in results["verdict"]


def test_build_parser_defaults_and_custom():
    args = build_parser().parse_args([])
    assert args.num_requests == 48
    assert args.users == 4
    assert args.seed == 1337
    assert args.results == DEFAULT_RESULTS
    assert args.real_num_requests == 16
    assert args.real_max_new_tokens == 16
    assert args.device == "cpu"
    assert args.checkpoint == DEFAULT_CHECKPOINT
    assert args.tokenizer == DEFAULT_TOKENIZER
    assert args.no_real_model is False
    custom = build_parser().parse_args(
        [
            "--num-requests",
            "12",
            "--users",
            "2",
            "--seed",
            "9",
            "--results",
            "out/online.json",
            "--real-num-requests",
            "4",
            "--real-max-new-tokens",
            "8",
            "--device",
            "cpu",
            "--no-real-model",
        ]
    )
    assert custom.num_requests == 12
    assert custom.users == 2
    assert custom.seed == 9
    assert custom.results == "out/online.json"
    assert custom.real_num_requests == 4
    assert custom.real_max_new_tokens == 8
    assert custom.no_real_model is True


def test_main_no_real_model_writes_and_prints(tmp_path, capsys):
    results_path = tmp_path / "online.json"
    rc = main(
        [
            "--num-requests",
            "24",
            "--users",
            "2",
            "--seed",
            "5",
            "--results",
            str(results_path),
            "--no-real-model",
        ]
    )
    assert rc == 0
    assert results_path.exists()
    output = capsys.readouterr().out
    assert "Wrote online eval results" in output
    assert "shadow_quality_delta" in output
    assert "real_blocked=True" in output
