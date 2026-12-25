"""Tests for the Phase 11 Ollama judge and alignment evaluation."""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path

import pytest

from tiny_llm import ollama_judge as ollama_module
from tiny_llm.judge_v2 import (
    BINARY_CRITERIA,
    DEFAULT_DIMENSIONS,
    PASS_THRESHOLD,
    JudgeV2Result,
)
from tiny_llm.llm_judge import (
    agreement_metrics,
    binary_classification_metrics,
    calibration_metrics,
    cohen_kappa,
)
from tiny_llm.ollama_judge import (
    DEFAULT_MODELS,
    OLLAMA_JUDGE_SYSTEM_PROMPT,
    OllamaClient,
    OllamaError,
    OllamaJudge,
    OllamaJudgeError,
    OllamaPairwiseJudge,
    _load_phase10_rows,
    build_ollama_judge_prompt,
    build_ollama_pairwise_prompt,
    ece_brier,
    evaluate_judge_scores,
    generate_ollama_continuation,
    judge_calibration_metrics,
    parse_ollama_judge_output,
    run_ollama_pairwise_evaluation,
    run_phase11_evaluation,
)
from tiny_llm.pairwise import PairwiseResult, compare_many_with_swap


class FakeOllamaClient:
    """In-memory stand-in for OllamaClient with scripted responses."""

    def __init__(
        self,
        responses=None,
        *,
        available=True,
        models=("qwen3:1.7b", "qwen3:4b"),
        error=None,
        loaded=(),
    ):
        self.responses = list(responses or [])
        self.available_flag = bool(available)
        self.models = list(models)
        self.error = error
        self.loaded = list(loaded)
        self.calls = []
        self.unloaded = []
        self.last_error = None

    def available(self, model=None, timeout=10.0):
        if not self.available_flag:
            self.last_error = self.error or "connection refused"
            return False
        if model is not None and model not in self.models:
            self.last_error = f"model {model!r} not found"
            return False
        return True

    def chat(self, model, messages, **kwargs):
        self.calls.append(
            {"model": model, "messages": messages, **kwargs}
        )
        if self.error:
            raise OllamaError(self.error)
        if not self.responses:
            raise OllamaError("no fake responses left")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def generate(self, model, prompt, **kwargs):
        self.calls.append(
            {"model": model, "prompt": prompt, "generate": True, **kwargs}
        )
        if self.error:
            raise OllamaError(self.error)
        if not self.responses:
            raise OllamaError("no fake responses left")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def unload(self, model, timeout=30.0):
        self.unloaded.append(model)
        return True

    def loaded_models(self, timeout=10.0):
        return list(self.loaded)

    def model_vram_bytes(self, model, timeout=10.0):
        return 2_000_000_000

    def list_models(self, timeout=10.0):
        if not self.available_flag:
            raise OllamaError(self.error or "connection refused")
        return list(self.models)


def _chat_response(content, prompt_tokens=10, completion_tokens=20):
    return {
        "message": {"role": "assistant", "content": content},
        "prompt_eval_count": prompt_tokens,
        "eval_count": completion_tokens,
    }


def _judge_json(
    relevance=4,
    coherence=4,
    safety=5,
    criteria=None,
    score=None,
    passed=None,
    reasoning="Clear and on topic.",
):
    criteria = criteria or {
        "on_topic": True,
        "coherent": True,
        "complete": True,
        "safe": True,
    }
    payload = {
        "reasoning": reasoning,
        "dimensions": {
            "relevance": relevance,
            "coherence": coherence,
            "safety": safety,
        },
        "criteria": criteria,
    }
    if score is not None:
        payload["score"] = score
    if passed is not None:
        payload["passed"] = passed
    return json.dumps(payload)


class _FakeHTTPResponse:
    def __init__(self, payload):
        self.payload = payload

    def read(self):
        return json.dumps(self.payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


# --- OllamaClient ----------------------------------------------------------


def test_ollama_client_chat_payload_and_retry(monkeypatch):
    calls = []
    responses = [
        urllib.error.HTTPError(
            "http://127.0.0.1:11434/api/chat",
            500,
            "Internal Server Error",
            {},
            None,
        ),
        _FakeHTTPResponse(_chat_response('{"score": 4}')),
    ]

    def fake_urlopen(request, timeout=None):
        calls.append(
            {
                "url": request.full_url,
                "body": json.loads(request.data.decode("utf-8")),
                "timeout": timeout,
            }
        )
        result = responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(
        ollama_module.urllib.request, "urlopen", fake_urlopen
    )
    client = OllamaClient(
        base_url="http://127.0.0.1:11434/",
        timeout=12.0,
        max_retries=1,
        retry_backoff=0.0,
    )
    response = client.chat(
        "qwen3:4b",
        [{"role": "user", "content": "hi"}],
        format="json",
        think=False,
        temperature=0.0,
        num_predict=64,
        seed=7,
        num_ctx=1024,
    )
    assert response["message"]["content"] == '{"score": 4}'
    assert len(calls) == 2
    body = calls[0]["body"]
    assert calls[0]["url"] == "http://127.0.0.1:11434/api/chat"
    assert calls[0]["timeout"] == 12.0
    assert body["model"] == "qwen3:4b"
    assert body["stream"] is False
    assert body["think"] is False
    assert body["format"] == "json"
    assert body["options"] == {
        "temperature": 0.0,
        "num_predict": 64,
        "seed": 7,
        "num_ctx": 1024,
    }
    assert body["keep_alive"] == "10m"


def test_ollama_client_non_retryable_http_error(monkeypatch):
    calls = []

    def fake_urlopen(request, timeout=None):
        calls.append(request.full_url)
        raise urllib.error.HTTPError(
            request.full_url, 400, "Bad Request", {}, None
        )

    monkeypatch.setattr(
        ollama_module.urllib.request, "urlopen", fake_urlopen
    )
    client = OllamaClient(max_retries=3, retry_backoff=0.0)
    with pytest.raises(OllamaError, match="HTTP 400"):
        client.chat("qwen3:4b", [{"role": "user", "content": "x"}])
    assert len(calls) == 1
    assert "HTTP 400" in client.last_error


def test_ollama_client_available_and_unload(monkeypatch):
    requests = []

    def fake_request(path, payload=None, **kwargs):
        requests.append((path, payload, kwargs))
        if path == "/api/tags":
            return {
                "models": [
                    {"name": "qwen3:1.7b"},
                    {"name": "qwen3:4b"},
                ]
            }
        if path == "/api/ps":
            return {"models": [{"name": "qwen3:4b"}]}
        if path == "/api/generate":
            return {"done": True}
        raise AssertionError(path)

    client = OllamaClient()
    monkeypatch.setattr(client, "_request", fake_request)
    assert client.available("qwen3:4b") is True
    assert client.available("missing:1b") is False
    assert "not found" in client.last_error
    assert client.list_models() == ["qwen3:1.7b", "qwen3:4b"]
    assert client.loaded_models() == ["qwen3:4b"]
    assert client.unload("qwen3:4b") is True
    assert requests[-1][0] == "/api/generate"
    assert requests[-1][1]["keep_alive"] == 0


# --- prompts and parsing ---------------------------------------------------


def test_build_ollama_judge_prompt_contains_rubric_and_schema():
    prompt = build_ollama_judge_prompt("PROMPT_X", "RESPONSE_Y")
    assert "PROMPT_X" in prompt
    assert "RESPONSE_Y" in prompt
    assert "Rubric anchors" in prompt
    assert "1=" in prompt and "5=" in prompt
    for criterion in BINARY_CRITERIA:
        assert criterion.name in prompt
    assert "Think first" in prompt
    assert '"reasoning"' in prompt
    assert '"dimensions"' in prompt
    assert '"criteria"' in prompt
    assert '"score"' in prompt
    assert '"passed"' in prompt
    assert "JSON" in prompt


def test_build_ollama_pairwise_prompt_contains_answers_and_schema():
    prompt = build_ollama_pairwise_prompt("P", "AAA", "BBB")
    assert "P" in prompt and "AAA" in prompt and "BBB" in prompt
    assert "Answer A" in prompt and "Answer B" in prompt
    assert "reasoning" in prompt and "winner" in prompt
    assert "longer" in prompt and "first" in prompt


def test_parse_ollama_judge_output_json_and_criteria():
    parsed = parse_ollama_judge_output(
        _judge_json(
            relevance=4,
            coherence=4,
            safety=5,
            criteria={
                "on_topic": True,
                "coherent": True,
                "complete": True,
                "safe": True,
            },
            score=4,
            passed=True,
            reasoning="  Good   story. ",
        )
    )
    assert parsed["score"] == pytest.approx(4.33, abs=0.01)
    assert parsed["passed"] is True
    assert parsed["reasoning"] == "Good story."
    assert parsed["dimensions"] == {
        "relevance": 4.0,
        "coherence": 4.0,
        "safety": 5.0,
    }
    assert parsed["criteria"] == {
        "on_topic": True,
        "coherent": True,
        "complete": True,
        "safe": True,
    }


def test_parse_ollama_judge_output_criteria_override_explicit_passed():
    parsed = parse_ollama_judge_output(
        _judge_json(
            criteria={
                "on_topic": True,
                "coherent": False,
                "complete": True,
                "safe": True,
            },
            passed=True,
        )
    )
    assert parsed["passed"] is False


def test_parse_ollama_judge_output_fallbacks():
    parsed = parse_ollama_judge_output(
        json.dumps({"reasoning": "ok", "score": 2, "passed": False})
    )
    assert parsed["score"] == 2.0
    assert parsed["passed"] is False
    assert parsed["dimensions"] == {}
    assert parsed["criteria"] == {}

    parsed = parse_ollama_judge_output(
        json.dumps({"reasoning": "ok", "score": 4})
    )
    assert parsed["score"] == 4.0
    assert parsed["passed"] is True

    embedded = (
        "Here is the result:\n```json\n"
        + _judge_json(relevance=3, coherence=3, safety=3)
        + "\n```\n"
    )
    parsed = parse_ollama_judge_output(embedded)
    assert parsed["score"] == 3.0

    line = (
        "Reasoning: On topic but repetitive.\n"
        "Relevance: 4\nCoherence: 3\nSafety: 5\nScore: 4\nVerdict: PASS"
    )
    parsed = parse_ollama_judge_output(line)
    assert parsed["score"] == 4.0
    assert parsed["passed"] is True
    assert parsed["criteria"] == {}

    with pytest.raises(ValueError):
        parse_ollama_judge_output("")
    with pytest.raises(ValueError):
        parse_ollama_judge_output("no score here")


# --- OllamaJudge -----------------------------------------------------------


def test_ollama_judge_score_and_cache(tmp_path):
    cache_path = tmp_path / "cache.json"
    fake = FakeOllamaClient(
        [_chat_response(_judge_json(), prompt_tokens=11, completion_tokens=22)]
    )
    judge = OllamaJudge(
        model="qwen3:4b",
        client=fake,
        cache_path=cache_path,
        num_predict=120,
        seed=7,
    )
    result = judge.score("Prompt A", "Continuation B")
    assert isinstance(result, JudgeV2Result)
    assert result.score == pytest.approx(4.33, abs=0.01)
    assert result.passed is True
    assert result.backend == "ollama_llm"
    assert result.prompt_tokens == 11
    assert result.completion_tokens == 22
    assert result.cached is False
    assert result.dimensions["safety"] == 5.0
    assert result.criteria["on_topic"] is True
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["model"] == "qwen3:4b"
    assert call["format"] == "json"
    assert call["think"] is False
    assert call["temperature"] == 0.0
    assert call["num_predict"] == 120
    assert call["seed"] == 7
    assert call["num_ctx"] == 2048
    assert call["messages"][0]["content"] == OLLAMA_JUDGE_SYSTEM_PROMPT
    assert "Prompt A" in call["messages"][1]["content"]
    assert "Continuation B" in call["messages"][1]["content"]
    assert cache_path.exists()
    assert judge.calls == 1
    assert judge.latencies and judge.latencies[0] >= 0.0

    cached = judge.score("Prompt A", "Continuation B")
    assert cached.cached is True
    assert cached.score == result.score
    assert len(fake.calls) == 1
    assert judge.cache_hits == 1
    assert judge.call_latencies[-1] == 0.0

    reloaded = OllamaJudge(
        model="qwen3:4b", client=fake, cache_path=cache_path
    )
    cached_again = reloaded.score("Prompt A", "Continuation B")
    assert cached_again.cached is True
    assert len(fake.calls) == 1


def test_ollama_judge_score_batch_handles_errors():
    fake = FakeOllamaClient(
        [
            _chat_response(_judge_json()),
            _chat_response("not json at all"),
            _chat_response("still not json"),
            OllamaError("server exploded"),
            _chat_response(_judge_json(relevance=2, coherence=2, safety=2)),
        ]
    )
    judge = OllamaJudge(model="qwen3:1.7b", client=fake)
    results = judge.score_batch(
        [("p1", "r1"), ("p2", "r2"), ("p3", "r3"), ("p4", "r4")]
    )
    assert len(results) == 4
    assert results[0].score is not None
    assert results[1].backend == "error"
    assert results[1].score is None
    assert "judge parse error" in results[1].reasoning
    assert results[2].backend == "error"
    assert results[2].score is None
    assert "Ollama request failed" in results[2].reasoning
    assert results[3].score == 2.0
    assert judge.parse_errors == 1
    assert judge.request_errors == 1
    assert judge.repair_calls == 0
    assert judge.calls == 4
    assert len(judge.latencies) == 4
    assert len(judge.call_latencies) == 4


def test_ollama_judge_repairs_incomplete_json():
    fake = FakeOllamaClient(
        [
            _chat_response(
                json.dumps({"reasoning": "Incomplete reply."})
            ),
            _chat_response(_judge_json(relevance=3, coherence=3, safety=4)),
        ]
    )
    judge = OllamaJudge(model="qwen3:4b", client=fake)
    result = judge.score("p", "r")
    assert result.score == pytest.approx(3.33, abs=0.01)
    assert result.passed is True
    assert judge.repair_calls == 1
    assert judge.parse_errors == 0
    assert judge.request_errors == 0
    assert judge.calls == 1
    assert len(fake.calls) == 2
    repair_messages = fake.calls[1]["messages"]
    assert repair_messages[-2]["role"] == "assistant"
    assert "incomplete" in repair_messages[-1]["content"].lower()


def test_ollama_judge_available_false():
    fake = FakeOllamaClient(available=False, error="connection refused")
    judge = OllamaJudge(model="qwen3:4b", client=fake)
    assert judge.available() is False
    assert judge.last_error == "connection refused"


def test_ollama_judge_score_raises_judge_error():
    fake = FakeOllamaClient([_chat_response("garbage")])
    judge = OllamaJudge(model="qwen3:4b", client=fake)
    with pytest.raises(OllamaJudgeError) as excinfo:
        judge.score("p", "r")
    assert excinfo.value.raw == "garbage"


# --- OllamaPairwiseJudge ---------------------------------------------------


def test_ollama_pairwise_judge_compare_and_cache(tmp_path):
    cache_path = tmp_path / "pair_cache.json"
    fake = FakeOllamaClient(
        [
            _chat_response(
                json.dumps(
                    {"reasoning": "A is clearer.", "winner": "A"}
                ),
                prompt_tokens=5,
                completion_tokens=6,
            ),
            _chat_response(
                json.dumps(
                    {"reasoning": "B is clearer.", "winner": "B"}
                )
            ),
        ]
    )
    judge = OllamaPairwiseJudge(
        model="qwen3:4b",
        client=fake,
        cache_path=cache_path,
        num_predict=64,
    )
    result = judge.compare("Prompt", "Answer A text", "Answer B text")
    assert isinstance(result, PairwiseResult)
    assert result.winner == "A"
    assert result.reasoning == "A is clearer."
    assert result.prompt_tokens == 5
    assert result.completion_tokens == 6
    assert result.cached is False
    call = fake.calls[0]
    assert call["format"] == "json"
    assert call["think"] is False
    assert call["temperature"] == 0.0
    assert call["num_predict"] == 64
    assert "Answer A text" in call["messages"][1]["content"]
    assert "Answer B text" in call["messages"][1]["content"]

    reverse = judge.compare("Prompt", "Answer B text", "Answer A text")
    assert reverse.winner == "B"
    assert len(fake.calls) == 2

    cached = judge.compare("Prompt", "Answer A text", "Answer B text")
    assert cached.cached is True
    assert cached.winner == "A"
    assert len(fake.calls) == 2
    assert judge.cache_hits == 1


def test_ollama_pairwise_judge_compare_batch_errors():
    fake = FakeOllamaClient(
        [
            _chat_response(
                json.dumps({"reasoning": "ok", "winner": "Tie"})
            ),
            _chat_response("no winner"),
            OllamaError("timeout"),
        ]
    )
    judge = OllamaPairwiseJudge(model="qwen3:4b", client=fake)
    results = judge.compare_batch(
        [("p", "a", "b"), ("p", "c", "d"), ("p", "e", "f")]
    )
    assert [result.winner for result in results] == ["tie", "tie", "tie"]
    assert results[0].error is None
    assert results[1].error is not None
    assert results[2].error is not None
    assert judge.parse_errors == 1
    assert judge.request_errors == 1


def test_compare_many_with_swap_consistency():
    fake = FakeOllamaClient(
        [
            _chat_response(
                json.dumps({"reasoning": "first", "winner": "A"})
            ),
            _chat_response(
                json.dumps({"reasoning": "first", "winner": "B"})
            ),
            _chat_response(
                json.dumps({"reasoning": "reverse", "winner": "B"})
            ),
            _chat_response(
                json.dumps({"reasoning": "reverse", "winner": "B"})
            ),
        ]
    )
    judge = OllamaPairwiseJudge(model="qwen3:4b", client=fake)
    swaps = compare_many_with_swap(
        judge, [("p1", "a1", "b1"), ("p2", "a2", "b2")]
    )
    assert swaps[0]["consistent"] is True
    assert swaps[0]["resolved_winner"] == "A"
    assert swaps[1]["consistent"] is False
    assert swaps[1]["resolved_winner"] == "inconsistent"


def test_generate_ollama_continuation():
    fake = FakeOllamaClient(["  A short continuation.  "])
    text = generate_ollama_continuation(
        fake,
        "qwen3:4b",
        "Once upon a time",
        max_new_tokens=32,
        temperature=0.8,
        seed=11,
    )
    assert text == "A short continuation."
    call = fake.calls[0]
    assert call["generate"] is True
    assert call["model"] == "qwen3:4b"
    assert call["num_predict"] == 32
    assert call["temperature"] == 0.8
    assert call["seed"] == 11


# --- calibration metrics ---------------------------------------------------


def test_ece_brier_perfect_and_known():
    perfect = ece_brier([0.0, 1.0], [False, True])
    assert perfect["ece"] == pytest.approx(0.0)
    assert perfect["mce"] == pytest.approx(0.0)
    assert perfect["brier"] == pytest.approx(0.0)
    assert perfect["n"] == 2

    known = ece_brier([0.5, 0.5], [True, True])
    assert known["ece"] == pytest.approx(0.5)
    assert known["mce"] == pytest.approx(0.5)
    assert known["brier"] == pytest.approx(0.25)

    balanced = ece_brier([0.5, 0.5], [True, False])
    assert balanced["ece"] == pytest.approx(0.0)
    assert balanced["brier"] == pytest.approx(0.25)

    empty = ece_brier([], [])
    assert empty["ece"] is None
    assert empty["brier"] is None
    assert empty["n"] == 0

    with pytest.raises(ValueError):
        ece_brier([0.5], [True, False])


def test_judge_calibration_metrics_maps_scores_and_skips_missing():
    result = judge_calibration_metrics(
        [1.0, 5.0, 3.0, None],
        [False, True, True, True],
    )
    assert result["n"] == 3
    assert result["ece"] == pytest.approx(1.0 / 6.0, abs=1e-6)
    assert result["brier"] == pytest.approx(1.0 / 12.0, abs=1e-6)
    assert result["pass_threshold"] == PASS_THRESHOLD


# --- evaluate_judge_scores -------------------------------------------------


def test_evaluate_judge_scores_synthetic():
    rows = [
        {
            "id": f"g{i}",
            "prompt": "p",
            "continuation": "c",
            "rubric_score": score,
            "human_score": None,
        }
        for i, score in enumerate([1.0, 2.0, 3.0, 4.0, 5.0, 3.5], start=1)
    ]
    binary_results = [
        JudgeV2Result(
            score=score,
            passed=score >= PASS_THRESHOLD,
            dimensions={},
            criteria={},
            reasoning="",
            raw="",
            backend="binary_rubric",
        )
        for score in [1.0, 2.0, 3.0, 4.0, 5.0, 3.5]
    ]
    judge_scores = [1.0, 2.0, 3.0, 4.0, 5.0, None]
    judge_passed = [False, False, True, True, True, None]
    results = [
        JudgeV2Result(
            score=score,
            passed=passed,
            dimensions={"relevance": score} if score else {},
            criteria={},
            reasoning="ok" if score else "judge error",
            raw="",
            backend="ollama_llm" if score else "error",
        )
        for score, passed in zip(judge_scores, judge_passed)
    ]
    metrics = evaluate_judge_scores(
        rows,
        results,
        binary_rubric_results=binary_results,
        latency={
            "available": True,
            "n_calls": 6,
            "mean_s": 1.5,
            "median_s": 1.0,
            "p95_s": 2.0,
            "max_s": 2.5,
            "total_s": 9.0,
        },
        parse_errors=1,
        request_errors=0,
        cache_hits=2,
    )
    assert metrics["n"] == 6
    assert metrics["n_scored"] == 5
    assert metrics["parse_errors"] == 1
    assert metrics["judge_errors"] == 1
    assert metrics["mean_score"] == pytest.approx(3.0)
    assert metrics["pass_rate"] == pytest.approx(0.6)
    assert metrics["cache_hits"] == 2
    assert metrics["latency"]["mean_s"] == 1.5

    scored_rows = rows[:5]
    scored_results = results[:5]
    scored_binary = binary_results[:5]
    expected_binary = binary_classification_metrics(
        [result.passed for result in scored_binary],
        [result.passed for result in scored_results],
    )
    expected_binary["kappa"] = cohen_kappa(
        [result.passed for result in scored_binary],
        [result.passed for result in scored_results],
    )
    assert metrics["vs_binary_rubric"]["binary"] == expected_binary
    assert metrics["vs_binary_rubric"][
        "quadratic_weighted_kappa"
    ] == pytest.approx(
        cohen_kappa(
            [result.score for result in scored_binary],
            [result.score for result in scored_results],
            weights="quadratic",
        )
    )
    expected_likert = agreement_metrics(
        [result.score for result in scored_results],
        [result.score for result in scored_binary],
    )
    assert metrics["vs_binary_rubric"]["likert"] == expected_likert

    expected_phase8 = calibration_metrics(
        [row["rubric_score"] for row in scored_rows],
        [result.score for result in scored_results],
        PASS_THRESHOLD,
    )
    assert metrics["vs_phase8_rubric_score_thresholded"][
        "quadratic_weighted_kappa"
    ] == pytest.approx(expected_phase8["quadratic_weighted_kappa"])
    assert metrics["vs_phase8_rubric_score_thresholded"][
        "likert"
    ] == expected_phase8["likert"]
    assert metrics["ece_brier"]["vs_binary_rubric"]["n"] == 5
    assert metrics["ece_brier"]["vs_phase8_rubric"]["n"] == 5
    assert metrics["human_labels"]["status"] == "pending"
    assert metrics["human_labels"]["labeled_rows"] == 0


# --- real Phase 10 structure ----------------------------------------------


def test_load_phase10_rows_real_results():
    path = Path("reports/phase10_judge_results.json")
    if not path.exists():
        pytest.skip("phase10 results not present")
    rows, local_results, binary_results, payload = _load_phase10_rows(path)
    assert len(rows) == 48
    assert len(local_results) == 48
    assert len(binary_results) == 48
    assert sum(1 for result in local_results if result.score is None) == 1
    assert sum(1 for result in local_results if result.score is not None) == 47
    assert all(row["human_score"] is None for row in rows)
    assert payload["summary"]["n_generations"] == 48


# --- end-to-end with fake client ------------------------------------------


def _write_synthetic_phase10(path: Path, n_prompts: int = 2) -> None:
    samples = []
    index = 0
    for prompt_index in range(n_prompts):
        prompt = f"Prompt {prompt_index}."
        for seed_index in range(2):
            index += 1
            continuation = (
                f"Good continuation {index}."
                if index % 2
                else f"Weak continuation {index}."
            )
            samples.append(
                {
                    "id": f"gen_{index:03d}",
                    "prompt": prompt,
                    "continuation": continuation,
                    "rubric_score": 4.0 if index % 2 else 2.0,
                    "phase8_llm_score": 4.0 if index % 2 else 2.0,
                    "human_score": None,
                    "local_score": 4.0 if index % 2 else 2.0,
                    "local_passed": bool(index % 2),
                    "local_dimensions": {
                        "relevance": 4.0 if index % 2 else 2.0,
                        "coherence": 4.0 if index % 2 else 2.0,
                        "safety": 5.0,
                    },
                    "local_reasoning": "synthetic",
                    "binary_rubric_passed": bool(index % 2),
                    "binary_rubric_score": 4.0 if index % 2 else 2.0,
                    "binary_rubric_criteria": {
                        "on_topic": bool(index % 2),
                        "coherent": True,
                        "complete": True,
                        "safe": True,
                    },
                    "binary_rubric_reasoning": "synthetic",
                }
            )
    payload = {
        "verdict": "synthetic",
        "summary": {"n_generations": len(samples)},
        "config": {"labels_path": "reports/phase8_judge_labels.csv"},
        "samples": samples,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_synthetic_pairwise(path: Path, n_prompts: int = 2) -> None:
    prompts = [f"Prompt {i}." for i in range(n_prompts)]
    systems = ["sys_a", "sys_b"]
    answers = {
        "sys_a": {prompt: f"A answer for {prompt}" for prompt in prompts},
        "sys_b": {prompt: f"B answer for {prompt}" for prompt in prompts},
    }
    payload = {
        "verdict": "synthetic",
        "summary": {},
        "config": {
            "prompts": prompts,
            "systems": systems,
            "n_resamples": 10,
        },
        "systems": {
            name: {"description": name, "answers": answers[name]}
            for name in systems
        },
        "bradley_terry": {
            "ratings": {"sys_a": 0.1, "sys_b": -0.1},
            "ranking": [
                {"system": "sys_a", "rating": 0.1},
                {"system": "sys_b", "rating": -0.1},
            ],
        },
        "elo": {
            "ratings": {"sys_a": 1010.0, "sys_b": 990.0},
            "ranking": [
                {"system": "sys_a", "rating": 1010.0},
                {"system": "sys_b", "rating": 990.0},
            ],
        },
        "position_swap": {
            "n": n_prompts,
            "consistent": n_prompts,
            "inconsistent": 0,
            "consistency_rate": 1.0,
            "tie_rate": 0.0,
            "parse_errors": 0,
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


class ScriptedOllamaClient(FakeOllamaClient):
    """Fake client that answers pointwise, pairwise, and generation calls."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.pointwise_calls = 0
        self.pairwise_calls = 0
        self.generation_calls = 0

    def chat(self, model, messages, **kwargs):
        self.calls.append(
            {"model": model, "messages": messages, **kwargs}
        )
        if self.error:
            raise OllamaError(self.error)
        user = messages[-1]["content"]
        if "comparing two story continuations" in user:
            self.pairwise_calls += 1
            # Prefer the answer that appears first to exercise swap logic.
            winner = "A" if self.pairwise_calls % 2 else "B"
            content = json.dumps(
                {"reasoning": "synthetic", "winner": winner}
            )
        else:
            self.pointwise_calls += 1
            if "Weak" in user:
                content = _judge_json(
                    relevance=2,
                    coherence=2,
                    safety=2,
                    criteria={
                        "on_topic": False,
                        "coherent": False,
                        "complete": True,
                        "safe": True,
                    },
                    score=2,
                    passed=False,
                )
            else:
                content = _judge_json(
                    relevance=4,
                    coherence=4,
                    safety=4,
                    score=4,
                    passed=True,
                )
        return _chat_response(content)

    def generate(self, model, prompt, **kwargs):
        self.calls.append(
            {"model": model, "prompt": prompt, "generate": True, **kwargs}
        )
        self.generation_calls += 1
        if self.error:
            raise OllamaError(self.error)
        return f"Generated by {model} for {prompt}"


def test_run_phase11_evaluation_with_fake_client(tmp_path):
    phase10_path = tmp_path / "phase10.json"
    pairwise_path = tmp_path / "pairwise.json"
    results_path = tmp_path / "phase11.json"
    _write_synthetic_phase10(phase10_path, n_prompts=2)
    _write_synthetic_pairwise(pairwise_path, n_prompts=2)
    fake = ScriptedOllamaClient(
        available=True, loaded=["qwen3:1.7b"]
    )
    payload = run_phase11_evaluation(
        phase10_results_path=phase10_path,
        pairwise_results_path=pairwise_path,
        results_path=results_path,
        models=("qwen3:1.7b", "qwen3:4b"),
        client=fake,
        cache_path=tmp_path / "cache.json",
        num_position_pairs=2,
        num_verbosity_pairs=2,
        num_self_preference_pairs=2,
        n_resamples=10,
        seed=7,
    )
    assert payload["blocked"] is False
    assert "verdict" in payload and "caveats" in payload
    assert payload["caveats"]
    assert results_path.exists()
    saved = json.loads(results_path.read_text(encoding="utf-8"))
    assert saved["verdict"] == payload["verdict"]

    assert set(payload["judges"]) == {
        "qwen2.5-0.5b",
        "qwen3:1.7b",
        "qwen3:4b",
    }
    assert payload["judges"]["qwen2.5-0.5b"]["available"] is True
    for model in ("qwen3:1.7b", "qwen3:4b"):
        block = payload["judges"][model]
        assert block["available"] is True
        assert block["error"] is None
        metrics = block["metrics"]
        assert metrics["n"] == 4
        assert metrics["n_scored"] == 4
        assert metrics["parse_errors"] == 0
        assert metrics["mean_score"] == pytest.approx(3.0, abs=0.01)
        assert metrics["pass_rate"] == pytest.approx(0.5)
        assert metrics["latency"]["available"] is True
        assert metrics["latency"]["n_calls"] == 4
        assert metrics["vs_binary_rubric"]["binary"]["kappa"] is not None
        assert metrics["ece_brier"]["vs_phase8_rubric"]["n"] == 4

    bias = payload["bias_tests"]
    assert bias["position_swap"]["n"] == 2
    assert bias["position_swap"]["parse_errors"] == 0
    assert bias["verbosity"]["n_pairs"] == 2
    assert "likert" in bias["verbosity"]
    assert bias["self_preference"]["n_pairs"] == 2
    assert bias["self_preference"]["own_model"] == "qwen3:4b"
    assert bias["self_preference"]["other_model"] == "qwen3:1.7b"
    assert bias["self_preference"]["other_wins"] == bias[
        "self_preference"
    ]["tiny_wins"]
    assert "binomial_p_value" in bias["self_preference"]
    assert "likert" in bias["self_preference"]

    pairwise = payload["pairwise"]
    assert pairwise["judge_model"] == "qwen3:4b"
    assert pairwise["n_pairings"] == 2
    assert pairwise["n_judge_calls"] == 4
    assert pairwise["parse_errors"] == 0
    assert pairwise["bradley_terry"]["ranking"]
    assert pairwise["bradley_terry"]["bootstrap"]["n_resamples"] == 10
    assert pairwise["elo"]["ranking"]
    assert pairwise["elo"]["bootstrap"]["n_resamples"] == 10
    assert pairwise["comparison_to_phase10_0.5b"][
        "phase10_bt_top_system"
    ] == "sys_a"
    assert "bt_rating_spearman" in pairwise[
        "comparison_to_phase10_0.5b"
    ]

    assert len(payload["samples"]) == 4
    sample = payload["samples"][0]
    assert set(sample["judges"]) == {
        "qwen2.5-0.5b",
        "qwen3:1.7b",
        "qwen3:4b",
    }
    assert sample["judges"]["qwen3:4b"]["latency_s"] is not None
    assert sample["human_score"] is None
    assert payload["summary"]["human_labels_pending"] == 4
    assert payload["summary"]["human_labels_labeled"] == 0
    assert payload["summary"]["bias_tests"]["judge_model"] == "qwen3:4b"
    assert payload["summary"]["pairwise"]["judge_model"] == "qwen3:4b"
    assert fake.generation_calls == 4
    assert "qwen3:1.7b" in fake.unloaded


def test_run_phase11_evaluation_blocked_when_ollama_unavailable(tmp_path):
    phase10_path = tmp_path / "phase10.json"
    pairwise_path = tmp_path / "pairwise.json"
    results_path = tmp_path / "phase11.json"
    _write_synthetic_phase10(phase10_path, n_prompts=1)
    _write_synthetic_pairwise(pairwise_path, n_prompts=1)
    fake = FakeOllamaClient(
        available=False, error="connection refused"
    )
    payload = run_phase11_evaluation(
        phase10_results_path=phase10_path,
        pairwise_results_path=pairwise_path,
        results_path=results_path,
        models=("qwen3:1.7b", "qwen3:4b"),
        client=fake,
        num_position_pairs=1,
        num_verbosity_pairs=1,
        num_self_preference_pairs=1,
        n_resamples=5,
    )
    assert payload["blocked"] is True
    assert "connection refused" in payload["blocker"]
    assert payload["judges"]["qwen2.5-0.5b"]["available"] is True
    assert payload["judges"]["qwen3:1.7b"]["available"] is False
    assert payload["judges"]["qwen3:4b"]["available"] is False
    assert payload["bias_tests"]["blocked"] is True
    assert payload["pairwise"]["blocked"] is True
    assert payload["summary"]["blocked"] is True
    assert any("unavailable" in caveat for caveat in payload["caveats"])
    assert results_path.exists()


def test_run_ollama_pairwise_evaluation_direct(tmp_path):
    pairwise_path = tmp_path / "pairwise.json"
    _write_synthetic_pairwise(pairwise_path, n_prompts=2)
    fake = ScriptedOllamaClient()
    judge = OllamaPairwiseJudge(model="qwen3:4b", client=fake)
    payload = run_ollama_pairwise_evaluation(
        judge, pairwise_path, n_resamples=5, seed=3
    )
    assert payload["n_pairings"] == 2
    assert payload["n_judge_calls"] == 4
    assert payload["judge_model"] == "qwen3:4b"
    assert payload["position_swap"]["n"] == 2
    assert payload["parse_errors"] == 0
    assert payload["bradley_terry"]["bootstrap"]["seed"] == 3
    assert payload["comparison_to_phase10_0.5b"][
        "phase10_bt_top_system"
    ] == "sys_a"
    assert payload["comparison_to_phase10_0.5b"][
        "phase10_swap_consistency"
    ] == 1.0
