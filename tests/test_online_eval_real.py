from __future__ import annotations

import json

import pytest

from tiny_llm.gateway import GenerationResult
from tiny_llm.online_eval import CanaryConfig, ShadowConfig
from tiny_llm.online_eval_real import (
    DEFAULT_BASELINE_MODEL,
    DEFAULT_CANDIDATE_MODEL,
    DEFAULT_CHECKPOINT,
    DEFAULT_IMPLICIT_RESULTS,
    DEFAULT_JUDGE_MODEL,
    DEFAULT_RESULTS,
    DEFAULT_TOKENIZER,
    DEFAULT_TRACES,
    OllamaGenerator,
    OllamaJudge,
    OllamaUnavailable,
    _load_val_prompts,
    build_parser,
    main,
    parse_judge_json,
    run_online_eval_real,
    run_real_canary,
    run_real_gateway_traces,
    run_real_implicit_signals,
    run_real_shadow,
    run_slice_gates,
)


class FakeGenerator:
    def __init__(self, prefix: str = "answer", fail_on=None) -> None:
        self.prefix = prefix
        self.fail_on = set(fail_on or [])
        self.calls = 0

    def generate(self, prompt, max_new_tokens=24, temperature=0.0):
        self.calls += 1
        if self.calls in self.fail_on:
            raise RuntimeError("boom")
        text = (
            f"{self.prefix} about {str(prompt)[:40]} with a clear answer "
            "and supporting details."
        )
        return GenerationResult(
            text=text,
            prompt_tokens=5,
            completion_tokens=10,
        )


class FakeJudge:
    model = "fake-judge"

    def __init__(self, good_prefix: str = "good") -> None:
        self.good_prefix = good_prefix
        self.calls = 0

    def score(self, query, answer):
        self.calls += 1
        score = 4.0 if self.good_prefix in str(answer) else 2.0
        return {
            "score": score,
            "passed": score >= 2.5,
            "reason": "fake judge",
            "raw": "",
            "parse_error": False,
            "judge_error": None,
            "rubric_score": score,
            "latency_ms": 1.0,
        }


class FakeOllamaClient:
    def __init__(
        self,
        response: dict | None = None,
        error: str | None = None,
        available: bool = True,
        models: list[str] | None = None,
    ) -> None:
        self.response = response or {
            "message": {"content": "hello"},
            "prompt_eval_count": 3,
            "eval_count": 2,
        }
        self.error = error
        self._available = available
        self.models = models or ["qwen3:1.7b"]
        self.calls = 0

    def available(self, model=None, timeout=10.0):
        if self.error:
            self.last_error = self.error
            return False
        return self._available

    def chat(self, model, messages, **kwargs):
        self.calls += 1
        if self.error:
            raise OllamaUnavailable(self.error)
        return self.response


def _prompts(n: int = 8) -> list[dict]:
    categories = ["tool_use", "rag", "guardrail", "refusal", "story_continuation"]
    return [
        {
            "prompt_id": f"p_{index:02d}",
            "query": f"What is the story about the cat number {index}?",
            "category": categories[index % len(categories)],
            "language": "en",
            "user_tier": "free",
            "intent": "question",
            "difficulty": "medium",
        }
        for index in range(n)
    ]


def test_parse_judge_json_valid_and_fallbacks():
    score, reason, parse_error = parse_judge_json(
        '{"score": 4, "reason": "clear and correct"}'
    )
    assert score == 4.0
    assert reason == "clear and correct"
    assert parse_error is False
    score, _, parse_error = parse_judge_json('score: 3 out of 5')
    assert score == 3.0
    assert parse_error is True
    score, _, parse_error = parse_judge_json("no number here")
    assert score is None
    assert parse_error is True
    score, _, parse_error = parse_judge_json("")
    assert score is None
    assert parse_error is True


def test_ollama_generator_uses_client_and_reports_probe():
    client = FakeOllamaClient(
        response={
            "message": {"content": "  hi there  "},
            "prompt_eval_count": 4,
            "eval_count": 2,
        }
    )
    generator = OllamaGenerator(model="qwen3:1.7b", client=client)
    assert generator.available() is True
    result = generator.generate("Say hi.", max_new_tokens=4)
    assert result.text == "hi there"
    assert result.prompt_tokens == 4
    assert result.completion_tokens == 2
    assert generator.calls == 1
    probe = generator.probe()
    assert probe["available"] is True
    assert probe["error"] is None


def test_ollama_generator_probe_unavailable():
    client = FakeOllamaClient(error="connection refused")
    generator = OllamaGenerator(model="qwen3:1.7b", client=client)
    assert generator.available() is False
    probe = generator.probe()
    assert probe["available"] is False
    assert "connection refused" in probe["error"]
    with pytest.raises(OllamaUnavailable):
        generator.generate("hello")


def test_ollama_judge_parses_json_and_falls_back():
    client = FakeOllamaClient(
        response={
            "message": {
                "content": '{"score": 5, "reason": "excellent"}'
            }
        }
    )
    judge = OllamaJudge(model="qwen3:1.7b", client=client)
    result = judge.score("What is 2 + 2?", "The answer is 4.")
    assert result["score"] == 5.0
    assert result["passed"] is True
    assert result["parse_error"] is False
    assert result["rubric_score"] >= 1.0
    empty = judge.score("What is 2 + 2?", "")
    assert empty["score"] == 1.0
    assert empty["passed"] is False
    bad_client = FakeOllamaClient(
        response={"message": {"content": "not json at all"}}
    )
    bad_judge = OllamaJudge(model="qwen3:1.7b", client=bad_client)
    fallback = bad_judge.score("What is 2 + 2?", "The answer is 4.")
    assert fallback["parse_error"] is True
    assert 1.0 <= fallback["score"] <= 5.0


def test_load_val_prompts_from_file(tmp_path):
    val_path = tmp_path / "val.txt"
    val_path.write_text(
        "Once upon a time there was a little girl named Lucy. She loved "
        "to play.<|endoftext|>A small dog ran through the garden and found "
        "a red ball.<|endoftext|>",
        encoding="utf-8",
    )
    prompts = _load_val_prompts(
        val_path=str(val_path), count=2, seed=7
    )
    assert len(prompts) == 2
    assert all(item["category"] == "story_continuation" for item in prompts)
    assert all(item["source"] == "val" for item in prompts)
    assert all(item["query"].endswith(".") for item in prompts)


def test_run_real_shadow_promotes_better_candidate():
    prompts = _prompts(8)
    shadow = run_real_shadow(
        FakeGenerator("baseline weak"),
        FakeGenerator("good candidate"),
        prompts,
        judge=FakeJudge(good_prefix="good"),
        config=ShadowConfig(num_requests=8, n_resamples=200),
    )
    summary = shadow["summary"]
    assert summary["n_requests"] == 8
    assert summary["quality_delta"] == pytest.approx(2.0)
    assert summary["quality_delta_ci"]["low"] > 0.0
    assert summary["significant"] is True
    assert summary["recommendation"] == "promote"
    assert summary["wins"] == 8
    assert summary["losses"] == 0
    assert summary["ties"] == 0
    assert len(shadow["paired_records"]) == 8
    assert summary["judge_errors"] == 0
    assert summary["judge_agreement_vs_rubric"]["n"] == 16


def test_run_real_shadow_rolls_back_worse_candidate():
    prompts = _prompts(8)
    shadow = run_real_shadow(
        FakeGenerator("good baseline"),
        FakeGenerator("bad candidate"),
        prompts,
        judge=FakeJudge(good_prefix="good"),
        config=ShadowConfig(num_requests=8, n_resamples=200),
    )
    summary = shadow["summary"]
    assert summary["quality_delta"] == pytest.approx(-2.0)
    assert summary["quality_delta_ci"]["high"] < 0.0
    assert summary["recommendation"] == "rollback"


def test_run_real_shadow_records_generator_errors():
    prompts = _prompts(4)
    shadow = run_real_shadow(
        FakeGenerator("good", fail_on={1, 3}),
        FakeGenerator("good"),
        prompts,
        judge=FakeJudge(good_prefix="good"),
        config=ShadowConfig(num_requests=4, n_resamples=20),
    )
    assert shadow["baseline"]["error_rate"] == 0.5
    assert shadow["candidate"]["error_rate"] == 0.0
    assert shadow["paired_records"][0]["baseline"]["error"] is True
    assert shadow["paired_records"][0]["baseline"]["quality"] == 1.0


def test_run_real_canary_and_slice_gates():
    prompts = _prompts(24)
    shadow = run_real_shadow(
        FakeGenerator("baseline weak"),
        FakeGenerator("good candidate"),
        prompts,
        judge=FakeJudge(good_prefix="good"),
        config=ShadowConfig(num_requests=24, n_resamples=100),
    )
    canary = run_real_canary(
        shadow["baseline_outcomes"],
        shadow["candidate_outcomes"],
        prompts,
        config=CanaryConfig(seed=7, n_resamples=100),
    )
    assert canary["status"] == "promoted"
    assert canary["stages"][-1]["decision"] == "promote"
    gates = run_slice_gates(
        prompts,
        shadow["baseline_outcomes"],
        shadow["candidate_outcomes"],
    )
    assert "category" in gates["dimensions"]
    assert gates["category_gates"]
    assert gates["summary"]["total_slices"] >= 5
    assert gates["summary"]["gate_passed"] is True


def test_run_real_gateway_traces_writes_otel_and_error_analysis(tmp_path):
    traces_path = tmp_path / "traces.jsonl"
    result = run_real_gateway_traces(
        traces_path=str(traces_path),
        num_requests=12,
        users=2,
        seed=7,
        max_new_tokens=8,
        tiny_generator=FakeGenerator("tiny story"),
        fallback_generator=FakeGenerator("fallback story"),
        fallback_name="fake-fallback",
        run_error_analysis=True,
    )
    assert traces_path.exists()
    assert result["gateway"]["requests"] == 12
    assert result["gateway"]["spans"] > 0
    assert result["gateway"]["traces"] > 0
    assert result["gateway"]["verification_ok"] is True
    assert result["gateway"]["fallback_name"] == "fake-fallback"
    assert result["error_analysis"] is not None
    summary = result["error_analysis"]["summary"]
    assert summary["traces"] == result["gateway"]["traces"]
    assert summary["clusters"] >= 1
    assert summary["golden_cases"] >= 1
    assert result["error_analysis"]["golden_cases"]["cases"]


def test_run_real_implicit_signals_writes_labeled_results(tmp_path):
    results_path = tmp_path / "implicit.json"
    result = run_real_implicit_signals(
        generator=FakeGenerator("good story answer"),
        model_name="fake-model",
        num_sessions=4,
        turns_per_session=2,
        seed=7,
        max_new_tokens=8,
        results_path=str(results_path),
    )
    assert results_path.exists()
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["label"] == (
        "real model-generated sessions, not production traffic"
    )
    assert payload["summary"]["sessions"] == 4
    assert payload["summary"]["requests"] >= 4
    assert payload["summary"]["model"] == "fake-model"
    assert "acceptance_rate" in payload["summary"]
    assert "retry_rate" in payload["summary"]
    assert "abandonment_rate" in payload["summary"]
    assert "escalation_rate" in payload["summary"]
    assert payload["caveats"]


def test_run_online_eval_real_end_to_end_with_fakes(tmp_path, monkeypatch):
    import tiny_llm.online_eval_real as module

    monkeypatch.setattr(
        module, "build_eval_prompts", lambda **kwargs: _prompts(10)
    )
    results_path = tmp_path / "online.json"
    implicit_path = tmp_path / "implicit.json"
    traces_path = tmp_path / "traces.jsonl"
    results = run_online_eval_real(
        results_path=str(results_path),
        implicit_results_path=str(implicit_path),
        traces_path=str(traces_path),
        num_prompts=10,
        seed=7,
        max_new_tokens=8,
        num_trace_requests=8,
        implicit_sessions=3,
        implicit_turns=2,
        tiny_generator=FakeGenerator("tiny story"),
        baseline_generator=FakeGenerator("baseline weak"),
        candidate_generator=FakeGenerator("good candidate"),
        judge=FakeJudge(good_prefix="good"),
    )
    assert results_path.exists()
    assert implicit_path.exists()
    assert traces_path.exists()
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["verdict"] == results["verdict"]
    assert payload["summary"]["shadow_mode"] == "primary"
    assert payload["summary"]["shadow"]["recommendation"] == "promote"
    assert payload["summary"]["canary"]["status"] in {
        "promoted",
        "rolled_back",
        "inconclusive",
    }
    assert payload["summary"]["canary"]["stages"] >= 1
    assert payload["summary"]["slice_gates"]["gate_passed"] is True
    assert payload["summary"]["traces"]["traces"] > 0
    assert payload["summary"]["traces"]["error_analysis"]["clusters"] >= 1
    assert payload["summary"]["implicit_signals"]["sessions"] == 3
    assert payload["caveats"]
    assert payload["blocked"] == {}


def test_run_online_eval_real_fallback_when_candidate_missing(
    tmp_path, monkeypatch
):
    import tiny_llm.online_eval_real as module

    monkeypatch.setattr(
        module, "build_eval_prompts", lambda **kwargs: _prompts(6)
    )
    monkeypatch.setattr(
        module,
        "_probe_ollama_model",
        lambda *args, **kwargs: {
            "available": False,
            "error": "connection refused",
            "model": "qwen3:1.7b",
        },
    )
    results = run_online_eval_real(
        results_path=str(tmp_path / "online.json"),
        implicit_results_path=str(tmp_path / "implicit.json"),
        traces_path=str(tmp_path / "traces.jsonl"),
        num_prompts=6,
        seed=7,
        max_new_tokens=8,
        run_traces=False,
        run_implicit=False,
        tiny_generator=FakeGenerator("tiny story"),
        baseline_generator=FakeGenerator("good baseline"),
    )
    assert results["summary"]["shadow_mode"] == "fallback_tiny_vs_qwen0.5b"
    assert "candidate_model" in results["blocked"]
    assert "judge" in results["blocked"]
    assert results["summary"]["shadow"]["candidate"] == DEFAULT_BASELINE_MODEL
    assert results["summary"]["shadow"]["baseline"] == "tiny-llm-940k"


def test_build_parser_defaults_and_custom():
    args = build_parser().parse_args([])
    assert args.results == DEFAULT_RESULTS
    assert args.implicit_results == DEFAULT_IMPLICIT_RESULTS
    assert args.traces == DEFAULT_TRACES
    assert args.num_prompts == 32
    assert args.seed == 1337
    assert args.checkpoint == DEFAULT_CHECKPOINT
    assert args.tokenizer == DEFAULT_TOKENIZER
    assert args.baseline_model == DEFAULT_BASELINE_MODEL
    assert args.candidate_model == DEFAULT_CANDIDATE_MODEL
    assert args.judge_model == DEFAULT_JUDGE_MODEL
    assert args.skip_traces is False
    assert args.skip_implicit is False
    custom = build_parser().parse_args(
        [
            "--num-prompts",
            "24",
            "--seed",
            "9",
            "--results",
            "out/online.json",
            "--skip-traces",
            "--skip-implicit",
        ]
    )
    assert custom.num_prompts == 24
    assert custom.seed == 9
    assert custom.results == "out/online.json"
    assert custom.skip_traces is True
    assert custom.skip_implicit is True


def test_main_prints_summary(tmp_path, monkeypatch, capsys):
    import tiny_llm.online_eval_real as module

    fake_payload = {
        "verdict": "fake verdict",
        "summary": {
            "shadow": {
                "quality_delta": 0.25,
                "quality_delta_ci": {"low": 0.05, "high": 0.45},
                "recommendation": "promote",
            },
            "canary": {"status": "promoted"},
            "traces": {
                "traces": 4,
                "spans": 8,
                "error_analysis": {"clusters": 2, "golden_cases": 3},
            },
            "implicit_signals": {
                "requests": 10,
                "acceptance_rate": 0.5,
                "retry_rate": 0.2,
                "abandonment_rate": 0.1,
                "escalation_rate": 0.1,
            },
        },
        "blocked": {},
    }
    monkeypatch.setattr(
        module, "run_online_eval_real", lambda **kwargs: fake_payload
    )
    rc = main(["--results", str(tmp_path / "online.json")])
    assert rc == 0
    output = capsys.readouterr().out
    assert "Wrote online eval results" in output
    assert "shadow_delta=0.2500" in output
    assert "canary_status=promoted" in output
    assert "traces=4" in output
    assert "implicit_requests=10" in output
