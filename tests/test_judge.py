"""Tests for the Phase 5 LLM judge and deterministic rubric fallback."""

from __future__ import annotations

import hashlib
import json
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tiny_llm.judge import (
    AnthropicJudge,
    JudgeError,
    JudgeResult,
    OpenAICompatibleJudge,
    RubricJudge,
    _extract_json_object,
    judge_available,
    judge_responses,
    make_judge,
)

PROMPT = (
    "Once upon a time, a little girl named Lily found a shiny red ball "
    "in the garden."
)
GOOD = (
    "She picked up the red ball and showed it to her mother. They played "
    "together in the garden until the sun went down."
)
REPETITIVE = (
    "The little girl looked at the little girl and the little girl smiled "
    "at the little girl."
)
TRUNCATED = "The little girl picked up the ball and ran to her"
OFF_TOPIC = (
    "The rocket launched into outer space with a loud roar and bright flames."
)

VERDICT = {
    "score": 4.5,
    "dimensions": {
        "coherence": 5,
        "grammar": 4,
        "creativity": 4,
        "completeness": 5,
    },
    "rationale": "coherent and complete",
}

ENV_VARS = (
    "ANTHROPIC_API_KEY",
    "LLM_JUDGE_API_KEY",
    "LLM_JUDGE_BACKEND",
    "LLM_JUDGE_BASE_URL",
    "LLM_JUDGE_MODEL",
    "OPENAI_API_KEY",
)


class _MockHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        body = json.loads(raw.decode("utf-8")) if raw else None
        self.server.requests.append(
            {
                "path": self.path,
                "headers": {k.lower(): v for k, v in self.headers.items()},
                "body": body,
            }
        )
        if self.server.responses:
            status, payload = self.server.responses.pop(0)
        else:
            status, payload = 500, {"error": "no response queued"}
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args):
        return


@pytest.fixture
def mock_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    server.requests = []
    server.responses = []
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.05},
        daemon=True,
    )
    thread.start()
    host, port = server.server_address[:2]
    yield f"http://{host}:{port}", server
    server.shutdown()
    thread.join(timeout=5)
    server.server_close()


@pytest.fixture
def clean_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.fixture
def sleeps(monkeypatch):
    recorded = []
    monkeypatch.setattr("tiny_llm.judge.time.sleep", recorded.append)
    return recorded


def _anthropic_payload(text):
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": text}],
    }


def _openai_payload(text):
    return {
        "id": "chatcmpl_test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
    }


def test_rubric_empty_response():
    result = RubricJudge().score(PROMPT, "   \n\t ")
    assert result.score == 1.0
    assert result.dimensions == {
        "coherence": 1.0,
        "grammar": 1.0,
        "creativity": 1.0,
        "completeness": 1.0,
    }
    assert result.rationale == "empty response"
    assert result.backend == "rubric"
    assert result.cached is False


def test_rubric_good_continuation():
    result = RubricJudge().score(PROMPT, GOOD)
    assert result.score == 5.0
    assert result.dimensions == {
        "coherence": 5.0,
        "grammar": 5.0,
        "creativity": 5.0,
        "completeness": 5.0,
    }
    assert "relevant to the prompt" in result.rationale
    assert result.backend == "rubric"


def test_rubric_repetitive_penalized():
    result = RubricJudge().score(PROMPT, REPETITIVE)
    assert result.score == 4.0
    assert result.dimensions["creativity"] == 1.0
    assert "repeats 'the little girl' 4 times" in result.rationale
    assert "low vocabulary diversity" in result.rationale


def test_rubric_truncated_penalized():
    result = RubricJudge().score(PROMPT, TRUNCATED)
    assert result.score == 3.88
    assert result.dimensions["completeness"] == 2.5
    assert result.rationale == "ends mid-sentence"


def test_rubric_off_topic_penalized():
    judge = RubricJudge()
    good = judge.score(PROMPT, GOOD)
    result = judge.score(PROMPT, OFF_TOPIC)
    assert result.score == 4.5
    assert result.dimensions["coherence"] == 3.0
    assert result.dimensions["coherence"] < good.dimensions["coherence"]
    assert result.score < good.score
    assert "no keyword overlap with prompt" in result.rationale


def test_rubric_deterministic_and_bounded():
    judge = RubricJudge()
    samples = [
        GOOD,
        REPETITIVE,
        TRUNCATED,
        OFF_TOPIC,
        "she smiled.",
        "The the the the the the the the the.",
        "The girl!!! $$$ ### 12345",
        "A" * 30 + " cat sat on the mat and looked at the moon.",
        "The little girl picked up the ball and ran to the garden.",
        "The little girl picked up the ball and ran to the",
    ]
    for response in samples:
        first = judge.score(PROMPT, response)
        second = judge.score(PROMPT, response)
        assert first == second
        assert 1.0 <= first.score <= 5.0
        assert set(first.dimensions) == {
            "coherence",
            "grammar",
            "creativity",
            "completeness",
        }
        for value in first.dimensions.values():
            assert 1.0 <= value <= 5.0
        assert first.rationale
        assert first.backend == "rubric"


def test_rubric_min_words_affects_completeness():
    short = "She smiled."
    default = RubricJudge().score(PROMPT, short)
    lenient = RubricJudge(min_words=2).score(PROMPT, short)
    assert (
        lenient.dimensions["completeness"]
        > default.dimensions["completeness"]
    )
    assert lenient.score > default.score


def test_rubric_grammar_penalizes_weird_tokens():
    judge = RubricJudge()
    clean = judge.score(PROMPT, "The little girl smiled at her mother.")
    weird = judge.score(
        PROMPT, "The little girl @@@### smiled at her mother."
    )
    assert weird.dimensions["grammar"] < clean.dimensions["grammar"]
    assert "unusual characters" in weird.rationale


def test_rubric_dangling_ending():
    result = RubricJudge().score(
        PROMPT, "The little girl picked up the ball and ran to the."
    )
    assert result.dimensions["completeness"] < 5.0
    assert "dangling word 'the'" in result.rationale


def test_rubric_punctuation_only_response():
    result = RubricJudge().score(PROMPT, "...")
    assert result.score == 1.0
    assert result.dimensions["completeness"] == 1.0
    assert result.rationale


def test_judge_result_to_dict():
    result = JudgeResult(
        score=4.0,
        dimensions={"coherence": 4.0, "grammar": 5.0},
        rationale="fine",
        backend="rubric",
    )
    payload = result.to_dict()
    assert payload == {
        "score": 4.0,
        "dimensions": {"coherence": 4.0, "grammar": 5.0},
        "rationale": "fine",
        "backend": "rubric",
        "cached": False,
    }
    payload["dimensions"]["coherence"] = 1.0
    assert result.dimensions["coherence"] == 4.0


def test_extract_json_object_code_fenced():
    text = '```json\n{"score": 4, "rationale": "ok"}\n```'
    assert _extract_json_object(text) == {"score": 4, "rationale": "ok"}


def test_extract_json_object_surrounding_prose():
    text = (
        'Here is my verdict:\n{"score": 4, "dimensions": {"grammar": 5}}\n'
        "Thanks!"
    )
    assert _extract_json_object(text) == {
        "score": 4,
        "dimensions": {"grammar": 5},
    }


def test_extract_json_object_braces_in_strings():
    text = '{"score": 5, "rationale": "uses {braces} nicely"}'
    assert _extract_json_object(text)["rationale"] == "uses {braces} nicely"


def test_extract_json_object_skips_invalid_prefix():
    text = 'note {not json} then {"score": 3}'
    assert _extract_json_object(text) == {"score": 3}


@pytest.mark.parametrize(
    "text",
    [
        "",
        "no json here",
        '{"score": 4',
        "```\nnot json\n```",
        '{"score": 4, "rationale": }',
    ],
)
def test_extract_json_object_invalid_raises(text):
    with pytest.raises(JudgeError):
        _extract_json_object(text)


def test_anthropic_success(mock_server, clean_env):
    base, server = mock_server
    fenced = "```json\n" + json.dumps(VERDICT) + "\n```"
    server.responses.append((200, _anthropic_payload(fenced)))
    judge = AnthropicJudge(
        api_key="test-key", base_url=base, model="claude-test"
    )
    result = judge.score(PROMPT, GOOD)
    assert result.score == 4.5
    assert result.dimensions == {
        "coherence": 5.0,
        "grammar": 4.0,
        "creativity": 4.0,
        "completeness": 5.0,
    }
    assert result.rationale == "coherent and complete"
    assert result.backend == "anthropic"
    assert result.cached is False
    assert len(server.requests) == 1
    request = server.requests[0]
    assert request["path"] == "/v1/messages"
    assert request["headers"]["x-api-key"] == "test-key"
    assert request["headers"]["anthropic-version"] == "2023-06-01"
    assert request["headers"]["content-type"].startswith(
        "application/json"
    )
    body = request["body"]
    assert body["model"] == "claude-test"
    assert body["max_tokens"] == 300
    assert body["temperature"] == 0
    assert len(body["messages"]) == 1
    assert body["messages"][0]["role"] == "user"
    content = body["messages"][0]["content"]
    assert PROMPT in content
    assert GOOD in content
    assert "JSON" in content


@pytest.mark.parametrize("status", [429, 500, 503])
def test_anthropic_retries_transient_errors(
    mock_server, clean_env, sleeps, status
):
    base, server = mock_server
    server.responses.append((status, {"error": "transient"}))
    server.responses.append((200, _anthropic_payload(json.dumps(VERDICT))))
    judge = AnthropicJudge(api_key="test-key", base_url=base)
    result = judge.score(PROMPT, GOOD)
    assert result.score == 4.5
    assert len(server.requests) == 2
    assert sleeps == [0.5]


def test_anthropic_retries_exhausted(mock_server, clean_env, sleeps):
    base, server = mock_server
    for _ in range(3):
        server.responses.append((500, {"error": "boom"}))
    judge = AnthropicJudge(
        api_key="test-key", base_url=base, max_retries=2
    )
    with pytest.raises(JudgeError, match="after 3 attempts"):
        judge.score(PROMPT, GOOD)
    assert len(server.requests) == 3
    assert sleeps == [0.5, 1.0]


def test_anthropic_401_raises_judge_error(mock_server, clean_env, sleeps):
    base, server = mock_server
    server.responses.append((401, {"error": "invalid api key"}))
    judge = AnthropicJudge(api_key="bad-key", base_url=base)
    with pytest.raises(JudgeError, match="401"):
        judge.score(PROMPT, GOOD)
    assert len(server.requests) == 1
    assert sleeps == []


def test_anthropic_invalid_json_raises_judge_error(mock_server, clean_env):
    base, server = mock_server
    server.responses.append((200, _anthropic_payload("not json at all")))
    judge = AnthropicJudge(api_key="test-key", base_url=base)
    with pytest.raises(JudgeError):
        judge.score(PROMPT, GOOD)


def test_anthropic_out_of_range_score_raises_judge_error(
    mock_server, clean_env
):
    base, server = mock_server
    bad = dict(VERDICT, score=6)
    server.responses.append((200, _anthropic_payload(json.dumps(bad))))
    judge = AnthropicJudge(api_key="test-key", base_url=base)
    with pytest.raises(JudgeError, match="out of range"):
        judge.score(PROMPT, GOOD)


def test_anthropic_missing_content_raises_judge_error(
    mock_server, clean_env
):
    base, server = mock_server
    server.responses.append((200, {"content": []}))
    judge = AnthropicJudge(api_key="test-key", base_url=base)
    with pytest.raises(JudgeError, match="no text content"):
        judge.score(PROMPT, GOOD)


def test_anthropic_cache_hit_avoids_second_request(
    mock_server, clean_env, tmp_path
):
    base, server = mock_server
    cache_path = tmp_path / "cache" / "judge_cache.json"
    server.responses.append((200, _anthropic_payload(json.dumps(VERDICT))))
    judge = AnthropicJudge(
        api_key="test-key",
        base_url=base,
        model="claude-test",
        cache_path=cache_path,
    )
    first = judge.score(PROMPT, GOOD)
    second = judge.score(PROMPT, GOOD)
    assert first.cached is False
    assert second.cached is True
    assert second.score == first.score
    assert second.dimensions == first.dimensions
    assert second.rationale == first.rationale
    assert len(server.requests) == 1
    assert cache_path.exists()
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    key = hashlib.sha256(
        f"claude-test|{PROMPT}|{GOOD}".encode("utf-8")
    ).hexdigest()
    assert key in cache
    assert cache[key]["score"] == 4.5
    assert cache[key]["cached"] is False

    reloaded = AnthropicJudge(
        api_key="test-key",
        base_url=base,
        model="claude-test",
        cache_path=cache_path,
    )
    third = reloaded.score(PROMPT, GOOD)
    assert third.cached is True
    assert len(server.requests) == 1


def test_anthropic_cache_stores_multiple_entries(
    mock_server, clean_env, tmp_path
):
    base, server = mock_server
    cache_path = tmp_path / "cache.json"
    server.responses.append((200, _anthropic_payload(json.dumps(VERDICT))))
    second_verdict = dict(VERDICT, score=3.0)
    server.responses.append(
        (200, _anthropic_payload(json.dumps(second_verdict)))
    )
    judge = AnthropicJudge(
        api_key="test-key", base_url=base, cache_path=cache_path
    )
    first = judge.score(PROMPT, GOOD)
    second = judge.score(PROMPT, TRUNCATED)
    assert first.score == 4.5
    assert second.score == 3.0
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    assert len(cache) == 2


def test_anthropic_missing_key_raises_value_error(clean_env):
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        AnthropicJudge()


def test_anthropic_uses_env_key(clean_env):
    clean_env.setenv("ANTHROPIC_API_KEY", "env-key")
    judge = AnthropicJudge()
    assert judge.api_key == "env-key"


def test_anthropic_timeout_retries_then_succeeds(
    clean_env, sleeps, monkeypatch
):
    calls = []

    class _FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            payload = _anthropic_payload(json.dumps(VERDICT))
            return json.dumps(payload).encode("utf-8")

    def fake_urlopen(request, timeout=None):
        calls.append((request.full_url, timeout))
        if len(calls) == 1:
            raise TimeoutError("timed out")
        return _FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    judge = AnthropicJudge(
        api_key="test-key",
        base_url="http://judge.invalid",
        timeout=2.5,
    )
    result = judge.score(PROMPT, GOOD)
    assert result.score == 4.5
    assert calls == [
        ("http://judge.invalid/v1/messages", 2.5),
        ("http://judge.invalid/v1/messages", 2.5),
    ]
    assert sleeps == [0.5]


def test_anthropic_url_error_retries_then_raises(
    clean_env, sleeps, monkeypatch
):
    calls = []

    def fake_urlopen(request, timeout=None):
        calls.append(request.full_url)
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    judge = AnthropicJudge(
        api_key="test-key",
        base_url="http://judge.invalid",
        max_retries=1,
    )
    with pytest.raises(JudgeError, match="after 2 attempts"):
        judge.score(PROMPT, GOOD)
    assert len(calls) == 2
    assert sleeps == [0.5]


def test_openai_success(mock_server, clean_env):
    base, server = mock_server
    text = "Here is the verdict:\n" + json.dumps(VERDICT)
    server.responses.append((200, _openai_payload(text)))
    judge = OpenAICompatibleJudge(
        api_key="test-key", base_url=base + "/v1", model="gpt-test"
    )
    result = judge.score(PROMPT, GOOD)
    assert result.score == 4.5
    assert result.dimensions["coherence"] == 5.0
    assert result.rationale == "coherent and complete"
    assert result.backend == "openai"
    assert result.cached is False
    assert len(server.requests) == 1
    request = server.requests[0]
    assert request["path"] == "/v1/chat/completions"
    assert request["headers"]["authorization"] == "Bearer test-key"
    assert request["headers"]["content-type"].startswith(
        "application/json"
    )
    body = request["body"]
    assert body["model"] == "gpt-test"
    assert body["temperature"] == 0
    assert body["max_tokens"] == 300
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert PROMPT in body["messages"][1]["content"]
    assert GOOD in body["messages"][1]["content"]


def test_openai_retry_on_500_then_success(mock_server, clean_env, sleeps):
    base, server = mock_server
    server.responses.append((500, {"error": "boom"}))
    server.responses.append((200, _openai_payload(json.dumps(VERDICT))))
    judge = OpenAICompatibleJudge(api_key="test-key", base_url=base)
    result = judge.score(PROMPT, GOOD)
    assert result.score == 4.5
    assert len(server.requests) == 2
    assert sleeps == [0.5]


def test_openai_401_raises_judge_error(mock_server, clean_env, sleeps):
    base, server = mock_server
    server.responses.append((401, {"error": "unauthorized"}))
    judge = OpenAICompatibleJudge(api_key="bad-key", base_url=base)
    with pytest.raises(JudgeError, match="401"):
        judge.score(PROMPT, GOOD)
    assert len(server.requests) == 1
    assert sleeps == []


def test_openai_cache_hit_avoids_second_request(
    mock_server, clean_env, tmp_path
):
    base, server = mock_server
    cache_path = tmp_path / "cache.json"
    server.responses.append((200, _openai_payload(json.dumps(VERDICT))))
    judge = OpenAICompatibleJudge(
        api_key="test-key",
        base_url=base,
        model="gpt-test",
        cache_path=cache_path,
    )
    first = judge.score(PROMPT, GOOD)
    second = judge.score(PROMPT, GOOD)
    assert first.cached is False
    assert second.cached is True
    assert len(server.requests) == 1
    key = hashlib.sha256(
        f"gpt-test|{PROMPT}|{GOOD}".encode("utf-8")
    ).hexdigest()
    assert key in json.loads(cache_path.read_text(encoding="utf-8"))


def test_openai_malformed_response_raises_judge_error(
    mock_server, clean_env
):
    base, server = mock_server
    server.responses.append((200, {"choices": []}))
    judge = OpenAICompatibleJudge(api_key="test-key", base_url=base)
    with pytest.raises(JudgeError, match="choices"):
        judge.score(PROMPT, GOOD)


def test_openai_missing_key_raises_value_error(clean_env):
    with pytest.raises(ValueError, match="API key"):
        OpenAICompatibleJudge()


def test_openai_env_key_precedence(clean_env):
    clean_env.setenv("OPENAI_API_KEY", "openai-key")
    assert OpenAICompatibleJudge().api_key == "openai-key"
    clean_env.setenv("LLM_JUDGE_API_KEY", "judge-key")
    assert OpenAICompatibleJudge().api_key == "judge-key"


def test_make_judge_explicit_backends(clean_env):
    assert isinstance(make_judge(), RubricJudge)
    assert isinstance(make_judge("rubric"), RubricJudge)
    assert isinstance(make_judge("anthropic", api_key="k"), AnthropicJudge)
    assert isinstance(
        make_judge("openai", api_key="k"), OpenAICompatibleJudge
    )
    with pytest.raises(ValueError):
        make_judge("unknown")


def test_make_judge_forwards_kwargs(clean_env):
    judge = make_judge("rubric", min_words=3)
    assert isinstance(judge, RubricJudge)
    assert judge.min_words == 3


def test_make_judge_auto_defaults_to_rubric(clean_env):
    assert isinstance(make_judge("auto"), RubricJudge)


def test_make_judge_auto_anthropic(clean_env):
    clean_env.setenv("ANTHROPIC_API_KEY", "anthropic-key")
    judge = make_judge("auto")
    assert isinstance(judge, AnthropicJudge)
    assert judge.api_key == "anthropic-key"


def test_make_judge_auto_openai_env(clean_env):
    clean_env.setenv("LLM_JUDGE_API_KEY", "judge-key")
    clean_env.setenv("LLM_JUDGE_BASE_URL", "http://localhost:9999/v1")
    clean_env.setenv("LLM_JUDGE_MODEL", "custom-model")
    judge = make_judge("auto")
    assert isinstance(judge, OpenAICompatibleJudge)
    assert judge.api_key == "judge-key"
    assert judge.base_url == "http://localhost:9999/v1"
    assert judge.model == "custom-model"


def test_make_judge_auto_openai_defaults(clean_env):
    clean_env.setenv("LLM_JUDGE_API_KEY", "judge-key")
    judge = make_judge("auto")
    assert isinstance(judge, OpenAICompatibleJudge)
    assert judge.base_url == "https://api.openai.com/v1"
    assert judge.model == "gpt-4o-mini"


def test_make_judge_auto_precedence(clean_env):
    clean_env.setenv("ANTHROPIC_API_KEY", "anthropic-key")
    clean_env.setenv("LLM_JUDGE_API_KEY", "judge-key")
    assert isinstance(make_judge("auto"), OpenAICompatibleJudge)
    clean_env.setenv("LLM_JUDGE_BACKEND", "anthropic")
    assert isinstance(make_judge("auto"), AnthropicJudge)
    clean_env.setenv("LLM_JUDGE_BACKEND", "openai")
    assert isinstance(make_judge("auto"), OpenAICompatibleJudge)


def test_make_judge_auto_explicit_backend_missing_key(clean_env):
    clean_env.setenv("LLM_JUDGE_BACKEND", "anthropic")
    with pytest.raises(ValueError):
        make_judge("auto")


def test_make_judge_auto_backend_rubric_overrides_keys(clean_env):
    clean_env.setenv("LLM_JUDGE_BACKEND", "rubric")
    clean_env.setenv("ANTHROPIC_API_KEY", "anthropic-key")
    clean_env.setenv("LLM_JUDGE_API_KEY", "judge-key")
    assert isinstance(make_judge("auto"), RubricJudge)
    info = judge_available("auto")
    assert info["backend"] == "rubric"
    assert info["llm_configured"] is False


def test_judge_available_no_env(clean_env, monkeypatch):
    def _no_network(*args, **kwargs):
        raise AssertionError("judge_available must not perform network calls")

    monkeypatch.setattr("urllib.request.urlopen", _no_network)
    info = judge_available("auto")
    assert info["backend"] == "rubric"
    assert info["llm_configured"] is False
    assert info["reason"]
    assert judge_available("rubric")["backend"] == "rubric"


def test_judge_available_anthropic(clean_env):
    clean_env.setenv("ANTHROPIC_API_KEY", "key")
    info = judge_available("auto")
    assert info["backend"] == "anthropic"
    assert info["llm_configured"] is True
    assert "ANTHROPIC_API_KEY" in info["reason"]
    clean_env.delenv("ANTHROPIC_API_KEY")
    info = judge_available("anthropic")
    assert info["backend"] == "anthropic"
    assert info["llm_configured"] is False
    assert "ANTHROPIC_API_KEY" in info["reason"]


def test_judge_available_openai(clean_env):
    clean_env.setenv("LLM_JUDGE_API_KEY", "key")
    info = judge_available("auto")
    assert info["backend"] == "openai"
    assert info["llm_configured"] is True
    assert "LLM_JUDGE_API_KEY" in info["reason"]
    clean_env.delenv("LLM_JUDGE_API_KEY")
    clean_env.setenv("OPENAI_API_KEY", "key")
    info = judge_available("openai")
    assert info["backend"] == "openai"
    assert info["llm_configured"] is True
    assert "OPENAI_API_KEY" in info["reason"]
    clean_env.delenv("OPENAI_API_KEY")
    info = judge_available("openai")
    assert info["llm_configured"] is False
    assert info["reason"]


def test_judge_available_backend_override_without_key(clean_env):
    clean_env.setenv("LLM_JUDGE_BACKEND", "openai")
    info = judge_available("auto")
    assert info["backend"] == "openai"
    assert info["llm_configured"] is False
    with pytest.raises(ValueError):
        judge_available("bogus")


def test_judge_responses_preserves_order_and_adds_verdicts():
    judge = RubricJudge()
    items = [
        {"id": 1, "prompt": PROMPT, "continuation": GOOD},
        {"id": 2, "prompt": PROMPT, "continuation": REPETITIVE},
        {"id": 3, "prompt": PROMPT, "continuation": TRUNCATED},
    ]
    original = [dict(item) for item in items]
    results = judge_responses(judge, items)
    assert [item["id"] for item in results] == [1, 2, 3]
    assert items == original
    assert all("judge" not in item for item in items)
    for item, result in zip(items, results):
        expected = judge.score(
            item["prompt"], item["continuation"]
        ).to_dict()
        assert result["judge"] == expected
        assert result["id"] == item["id"]
        assert result["prompt"] == item["prompt"]
        assert result["continuation"] == item["continuation"]
    assert results[0]["judge"]["score"] > results[1]["judge"]["score"]
    assert results[0]["judge"]["score"] > results[2]["judge"]["score"]


def test_judge_responses_custom_keys():
    judge = RubricJudge()
    items = [{"prompt_text": PROMPT, "response_text": GOOD}]
    results = judge_responses(
        judge, items, prompt_key="prompt_text", response_key="response_text"
    )
    assert len(results) == 1
    assert results[0]["judge"]["backend"] == "rubric"
    assert results[0]["judge"]["score"] == 5.0


def test_judge_responses_empty_list():
    assert judge_responses(RubricJudge(), []) == []
