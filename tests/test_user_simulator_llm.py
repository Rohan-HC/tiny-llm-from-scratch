"""Tests for the Phase 11 LLM user simulator (no network; fake LLM client)."""

from __future__ import annotations

import json

import pytest

from tiny_llm.user_simulator import (
    ScriptedPolicyAssistant,
    SimulatedUser,
    default_corrections,
    run_dialogue,
)
from tiny_llm.user_simulator_llm import (
    DEFAULT_MODEL,
    DEFAULT_RESULTS,
    LLMAssistantPolicy,
    LLMUserSimulator,
    OllamaClient,
    OllamaError,
    _clean_reply,
    build_parser,
    build_scenarios,
    compute_satisfaction_proxy,
    run_llm_dialogue,
    run_llm_user_simulator_evaluation,
)


class FakeLLMClient:
    """Deterministic in-memory stand-in for OllamaClient."""

    def __init__(
        self,
        responses=None,
        available: bool = True,
        availability_error: str | None = None,
        fail_after: int | None = None,
        host: str = "fake://ollama",
    ) -> None:
        self.responses = list(responses or [])
        self.available = available
        self.availability_error = availability_error
        self.fail_after = fail_after
        self.host = host
        self.calls: list[dict] = []
        self._index = 0

    def check_available(self, model: str):
        if self.available:
            return True, None
        return False, self.availability_error or "fake unavailable"

    def chat(
        self,
        messages,
        *,
        model: str = DEFAULT_MODEL,
        temperature: float = 0.2,
        seed: int = 1337,
        max_tokens: int = 128,
        role: str = "generic",
        think: bool = False,
        num_ctx: int | None = None,
        num_gpu: int | None = None,
    ) -> str:
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise OllamaError("simulated Ollama failure")
        prompt = "\n".join(str(m.get("content", "")) for m in messages)
        self.calls.append(
            {
                "role": role,
                "model": model,
                "temperature": temperature,
                "seed": seed,
                "max_tokens": max_tokens,
                "think": think,
                "num_ctx": num_ctx,
                "num_gpu": num_gpu,
                "messages": messages,
                "prompt": prompt,
                "latency_s": 0.01,
                "ok": True,
                "prompt_eval_count": 10,
                "eval_count": 12,
                "eval_duration_s": 0.1,
                "tokens_per_second": 120.0,
                "error": None,
                "attempt": 1,
            }
        )
        if self.responses:
            response = self.responses[min(self._index, len(self.responses) - 1)]
            self._index += 1
            if callable(response):
                return response(prompt, role)
            return response
        return self._auto(messages, role)

    @staticmethod
    def _auto(messages, role: str) -> str:
        prompt = "\n".join(str(m.get("content", "")) for m in messages)
        lower = prompt.lower()
        if role == "user_initial":
            return (
                "Plan a 3-day weekend in Lisbon for two friends under £600. "
                "Keep every reply at or under 40 words, never mention flights "
                "or hotels, do not use emojis, and stay at or under £600 "
                "total. Start with the itinerary."
            )
        if role == "user_correction":
            return (
                "That reply broke my constraint — please fix it and keep "
                "every reply under 40 words."
            )
        if role == "user_follow_up":
            missing_line = ""
            for line in prompt.splitlines():
                if line.startswith("Goal components still missing:"):
                    missing_line = line.lower()
                    break
            if "packing_list" in missing_line and "budget" not in missing_line:
                return "Now give me the packing list."
            if "budget" in missing_line:
                return "Now give me the budget breakdown."
            if "itinerary" in missing_line:
                return "Now give me the itinerary."
            return "Please continue with the missing part."
        if role == "assistant":
            user_messages = [
                str(m.get("content", ""))
                for m in messages
                if m.get("role") == "user"
            ]
            last = user_messages[-1].lower() if user_messages else ""
            if "pack" in last:
                return "Packing list: passport, adapter, sneakers, rain jacket."
            if "budget" in last:
                return (
                    "Budget: £540 total — £180 stay, £140 food, £120 "
                    "transport, £100 sights."
                )
            if "itinerary" in last or "day" in last:
                return "Day 1: Alfama walk. Day 2: Belem tower. Day 3: LX Factory."
            if "too long" in last or "constraint" in last:
                return "Day 1: walk. Day 2: museum. Day 3: park."
            return "Here is a concise plan."
        return "Okay."


def _strip_latency(value):
    if isinstance(value, dict):
        return {
            key: _strip_latency(item)
            for key, item in value.items()
            if key
            not in (
                "latency_s",
                "ollama_latency_s",
                "mean_call_latency_s",
                "mean_latency_s",
                "mean_latency_s_delta",
                "total_latency_s",
                "total_ollama_latency_s",
                "mean_ollama_call_latency_s",
            )
        }
    if isinstance(value, list):
        return [_strip_latency(item) for item in value]
    return value


def test_build_scenarios_and_scripted_baseline_compatibility():
    scenarios = build_scenarios()
    assert len(scenarios) == 5
    assert len({scenario.persona.name for scenario in scenarios}) == 5
    assert len({scenario.city for scenario in scenarios}) == 5
    for scenario in scenarios:
        assert scenario.persona.max_words == 40
        assert scenario.persona.forbidden_terms == (
            "flight",
            "flights",
            "hotel",
            "hotels",
        )
        assert scenario.persona.no_emoji is True
        assert scenario.persona.budget_cap_gbp == 600.0
        assert len(scenario.persona.constraints) == 4
        assert scenario.goal.components == (
            "itinerary",
            "budget",
            "packing_list",
        )
        assert scenario.scripted_turns[0].kind == "initial"
        assert scenario.scripted_turns[-1].kind == "closing"
        user = SimulatedUser(
            scenario.persona,
            scenario.goal,
            scenario.scripted_turns,
            default_corrections(scenario.persona),
            max_turns=8,
        )
        result = run_dialogue(
            ScriptedPolicyAssistant("compliant"), user, max_turns=8
        )
        assert result["task_success"] is True
        assert result["total_turns"] == 3
        assert result["constraint_violations_total"] == 0


def test_llm_user_initial_turn_prompt_and_determinism():
    scenario = build_scenarios()[0]
    client = FakeLLMClient()
    user = LLMUserSimulator(
        scenario.persona,
        scenario.goal,
        client,
        seed=1337,
        temperature=0.2,
    )
    turn = user.initial_turn()
    assert turn.kind == "initial"
    assert turn.fallback_used is False
    assert "Lisbon" in turn.text
    call = client.calls[0]
    assert call["role"] == "user_initial"
    assert call["model"] == DEFAULT_MODEL
    assert call["temperature"] == 0.2
    assert call["seed"] == 1337
    assert call["think"] is False
    assert "Maya" in call["prompt"]
    assert "Lisbon" in call["prompt"]
    assert "Keep every reply at or under 40 words." in call["prompt"]
    assert "Never mention flights or hotels." in call["prompt"]
    assert "Do not use emojis." in call["prompt"]
    assert "Stay at or under £600 total." in call["prompt"]
    user.reset()
    second = user.initial_turn()
    assert second.text == turn.text
    assert client.calls[1]["seed"] == 1337


def test_llm_user_follow_up_and_stop_when_goal_complete():
    scenario = build_scenarios()[0]
    client = FakeLLMClient()
    user = LLMUserSimulator(scenario.persona, scenario.goal, client, seed=1337)
    history = [
        {"role": "user", "content": "Plan a trip."},
        {
            "role": "assistant",
            "content": "Day 1: walk. Day 2: museum. Day 3: park.",
        },
    ]
    turn = user.next_turn(
        history=history, violations=[], components_seen={"itinerary"}
    )
    assert turn is not None
    assert turn.kind == "follow_up"
    assert turn.expects == "budget"
    assert "budget" in turn.text.lower()
    call = client.calls[0]
    assert call["role"] == "user_follow_up"
    assert "still missing: budget, packing_list" in call["prompt"]
    assert "Day 1: walk." in call["prompt"]
    assert (
        user.next_turn(
            history=history,
            violations=[],
            components_seen={"itinerary", "budget", "packing_list"},
        )
        is None
    )


def test_llm_user_correction_and_fallback():
    scenario = build_scenarios()[0]
    client = FakeLLMClient(
        responses=["", "Please keep every reply under 40 words."]
    )
    user = LLMUserSimulator(scenario.persona, scenario.goal, client, seed=1337)
    violations = [{"constraint": "max_words", "detail": "43 words > 40"}]
    assert user.correction_available("max_words") is True
    turn = user.next_turn(
        history=[
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "long reply"},
        ],
        violations=violations,
        components_seen=set(),
    )
    assert turn is not None
    assert turn.kind == "correction"
    assert turn.expects == "max_words"
    assert turn.fallback_used is True
    assert turn.text == default_corrections(scenario.persona)["max_words"]
    assert user.correction_available("max_words") is False
    assert user.issued_corrections() == ["max_words"]
    assert "broke your constraint" in client.calls[0]["prompt"]
    assert "43 words > 40" in client.calls[0]["prompt"]
    assert "Do not repeat any forbidden words" in client.calls[0]["prompt"]
    assert "Focus your correction on this constraint: max_words" in client.calls[0]["prompt"]

    turn2 = user.next_turn(
        history=[],
        violations=[
            {"constraint": "forbidden_terms", "detail": "found flight"}
        ],
        components_seen=set(),
    )
    assert turn2 is not None
    assert turn2.kind == "correction"
    assert turn2.expects == "forbidden_terms"
    assert turn2.fallback_used is False
    assert turn2.text == "Please keep every reply under 40 words."

    assert (
        user.next_turn(
            history=[], violations=violations, components_seen=set()
        )
        is None
    )
    with pytest.raises(ValueError):
        user.issue_correction("max_words")
    with pytest.raises(ValueError):
        user.issue_correction("unknown_constraint")


def test_llm_user_rejects_assistant_like_or_too_long_output():
    scenario = build_scenarios()[0]
    client = FakeLLMClient(
        responses=[
            "Day 1: walk. Day 2: museum. Day 3: park.",
            " ".join(["word"] * 100),
        ]
    )
    user = LLMUserSimulator(scenario.persona, scenario.goal, client, seed=1337)
    first = user.initial_turn()
    assert first.fallback_used is True
    assert first.text.startswith(scenario.goal.description)
    second = user.next_turn(
        history=[], violations=[], components_seen={"itinerary"}
    )
    assert second is not None
    assert second.fallback_used is True
    assert second.text == "Please give me the budget breakdown and the packing list."


def test_llm_assistant_policy_cleans_think_and_passes_history():
    client = FakeLLMClient(
        responses=[
            "<think>hidden</think>\nAssistant: Day 1: walk. Day 2: museum. Day 3: park."
        ]
    )
    assistant = LLMAssistantPolicy(client, seed=1337)
    history = [
        {"role": "user", "content": "Plan a trip."},
        {"role": "assistant", "content": "Sure."},
    ]
    reply = assistant.respond("Now give me the itinerary.", history)
    assert reply == "Day 1: walk. Day 2: museum. Day 3: park."
    call = client.calls[0]
    assert call["role"] == "assistant"
    assert call["model"] == DEFAULT_MODEL
    assert call["temperature"] == 0.2
    assert call["seed"] == 1337 + 131
    assert call["think"] is False
    assert call["messages"][0]["role"] == "system"
    assert "helpful assistant" in call["messages"][0]["content"].lower()
    assert call["messages"][1] == {"role": "user", "content": "Plan a trip."}
    assert call["messages"][2] == {"role": "assistant", "content": "Sure."}
    assert call["messages"][-1] == {
        "role": "user",
        "content": "Now give me the itinerary.",
    }
    empty = LLMAssistantPolicy(FakeLLMClient(responses=[""]))
    assert empty.respond("hello") != ""


def test_run_llm_dialogue_success_with_fake_client():
    scenario = build_scenarios()[0]
    client = FakeLLMClient()
    user = LLMUserSimulator(scenario.persona, scenario.goal, client, seed=1337)
    assistant = LLMAssistantPolicy(client, seed=1337)
    result = run_llm_dialogue(assistant, user, max_turns=6, client=client)
    assert result["task_success"] is True
    assert result["goal_complete"] is True
    assert result["components_delivered"] == ["budget", "itinerary", "packing_list"]
    assert result["components_missing"] == []
    assert result["total_turns"] == 3
    assert result["turns_to_completion"] == 3
    assert result["turns_to_success"] == 3
    assert result["constraint_violations_total"] == 0
    assert result["violating_turns"] == 0
    assert result["corrections_issued"] == 0
    assert result["recovery_rate"] is None
    assert result["user_satisfaction_proxy"] == 1.0
    assert result["user_type"] == "llm"
    assert result["assistant_type"] == "llm"
    assert result["model"] == DEFAULT_MODEL
    assert result["ollama_calls"] == 6
    assert result["latency_s"] >= 0.0
    assert result["tokens_per_second"] == pytest.approx(120.0)
    assert [turn["user_kind"] for turn in result["turns"]] == [
        "initial",
        "follow_up",
        "follow_up",
    ]


def test_run_llm_dialogue_with_scripted_drifting_assistant():
    scenario = build_scenarios()[0]
    client = FakeLLMClient()
    user = LLMUserSimulator(scenario.persona, scenario.goal, client, seed=1337)
    assistant = ScriptedPolicyAssistant("drifting")
    result = run_llm_dialogue(assistant, user, max_turns=6, client=client)
    assert result["task_success"] is True
    assert result["goal_complete"] is True
    assert result["total_turns"] == 4
    assert result["turns_to_completion"] == 4
    assert result["turns_to_success"] == 4
    assert result["constraint_violations_total"] == 2
    assert result["violating_turns"] == 1
    assert result["violations_by_constraint"] == {
        "forbidden_terms": 1,
        "max_words": 1,
    }
    assert result["corrections_issued"] == 1
    assert result["corrections_recovered"] == 1
    assert result["recovery_rate"] == 1.0
    assert result["correction_rate"] == 1.0
    assert result["assistant_type"] == "scripted"
    assert result["policy"] == "drifting"
    assert result["turns"][2]["user_kind"] == "correction"
    assert result["turns"][2]["violation_constraints"] == []
    assert result["ollama_calls"] == 4


def test_run_llm_dialogue_with_scripted_stubborn_assistant():
    scenario = build_scenarios()[0]
    client = FakeLLMClient()
    user = LLMUserSimulator(scenario.persona, scenario.goal, client, seed=1337)
    assistant = ScriptedPolicyAssistant("stubborn")
    result = run_llm_dialogue(assistant, user, max_turns=6, client=client)
    assert result["task_success"] is False
    assert result["goal_complete"] is False
    assert result["corrections_issued"] == 2
    assert result["corrections_recovered"] == 0
    assert result["recovery_rate"] == 0.0
    assert result["unresolved_corrections"] == 2
    assert result["total_turns"] == 4
    assert result["violating_turns"] == 3
    assert result["user_satisfaction_proxy"] < 1.0


def test_run_llm_dialogue_with_scripted_partial_assistant():
    scenario = build_scenarios()[0]
    client = FakeLLMClient()
    user = LLMUserSimulator(scenario.persona, scenario.goal, client, seed=1337)
    assistant = ScriptedPolicyAssistant("partial")
    result = run_llm_dialogue(assistant, user, max_turns=6, client=client)
    assert result["task_success"] is False
    assert result["goal_complete"] is False
    assert result["components_missing"] == ["packing_list"]
    assert result["total_turns"] == 6
    assert result["constraint_violations_total"] == 0
    assert result["corrections_issued"] == 0


def test_run_llm_dialogue_llm_assistant_correction_and_recovery():
    scenario = build_scenarios()[0]
    long_reply = (
        "Day 1: walk. Day 2: museum. Day 3: park. "
        + " ".join(["word"] * 45)
        + " flight hotel"
    )
    client = FakeLLMClient(
        responses=[
            "Plan a 3-day weekend in Lisbon for two under £600. Keep every reply under 40 words, never mention flights or hotels, no emojis, stay under £600. Start with the itinerary.",
            long_reply,
            "That reply was too long — please keep every reply under 40 words.",
            "Day 1: walk. Day 2: museum. Day 3: park.",
            "Now give me the budget breakdown.",
            "Budget: £540 total — £180 stay, £140 food, £120 transport, £100 sights.",
            "Now give me the packing list.",
            "Packing list: passport, adapter, sneakers, rain jacket.",
        ]
    )
    user = LLMUserSimulator(scenario.persona, scenario.goal, client, seed=1337)
    assistant = LLMAssistantPolicy(client, seed=1337)
    result = run_llm_dialogue(assistant, user, max_turns=6, client=client)
    assert result["task_success"] is True
    assert result["total_turns"] == 4
    assert result["turns_to_completion"] == 4
    assert result["turns_to_success"] == 4
    assert result["violating_turns"] == 1
    assert result["constraint_violations_total"] == 2
    assert result["violations_by_constraint"] == {
        "forbidden_terms": 1,
        "max_words": 1,
    }
    assert result["corrections_issued"] == 1
    assert result["corrections_recovered"] == 1
    assert result["recovery_rate"] == 1.0
    assert result["correction_rate"] == 1.0
    assert result["turns"][0]["violation_constraints"] == [
        "max_words",
        "forbidden_terms",
    ]
    assert result["turns"][1]["user_kind"] == "correction"
    assert result["turns"][1]["violation_constraints"] == []
    assert result["user_satisfaction_proxy"] == pytest.approx(0.925)


def test_compute_satisfaction_proxy():
    full = compute_satisfaction_proxy(
        {
            "components_delivered": ["a", "b", "c"],
            "components_missing": [],
            "total_turns": 3,
            "violating_turns": 0,
            "corrections_issued": 0,
            "corrections_recovered": 0,
        }
    )
    assert full == 1.0
    partial = compute_satisfaction_proxy(
        {
            "components_delivered": ["a", "b"],
            "components_missing": ["c"],
            "total_turns": 4,
            "violating_turns": 1,
            "corrections_issued": 1,
            "corrections_recovered": 1,
        }
    )
    assert partial == pytest.approx(0.5 * (2 / 3) + 0.3 * 0.75 + 0.2)
    empty = compute_satisfaction_proxy(
        {
            "components_delivered": [],
            "components_missing": ["a"],
            "total_turns": 0,
            "violating_turns": 0,
            "corrections_issued": 0,
            "corrections_recovered": 0,
        }
    )
    assert empty == pytest.approx(0.5)


def test_evaluation_with_fake_client_full_matrix_and_determinism(tmp_path):
    results_path = tmp_path / "phase11.json"
    results = run_llm_user_simulator_evaluation(
        results_path=results_path,
        max_turns=6,
        seed=1337,
        client=FakeLLMClient(),
        include_4b_subset=False,
    )
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == results
    assert results["available"] is True
    assert results["verdict"]
    assert results["summary"]["personas_evaluated"] == 5
    llm_llm = results["summary"]["llm_user__llm_assistant"]
    assert llm_llm["task_success_rate"] == 1.0
    assert llm_llm["mean_satisfaction_proxy"] == 1.0
    llm_scripted = results["summary"]["llm_user__scripted_assistant"]
    assert llm_scripted["task_success_rate"] == 1.0
    assert llm_scripted["corrections_issued"] == 5
    assert llm_scripted["corrections_recovered"] == 5
    assert results["summary"]["scripted_user__llm_assistant"][
        "task_success_rate"
    ] == 1.0
    baseline = results["summary"]["scripted_user__scripted_policies"]
    assert baseline["conversations"] == 20
    assert baseline["task_successes"] == 10
    assert baseline["task_success_rate"] == 0.5
    by_policy = results["summary"]["scripted_baseline_by_policy"]
    assert by_policy["compliant"]["task_success_rate"] == 1.0
    assert by_policy["drifting"]["task_success_rate"] == 1.0
    assert by_policy["stubborn"]["task_success_rate"] == 0.0
    assert by_policy["partial"]["task_success_rate"] == 0.0
    assert len(results["conversations"]) == 35
    assert results["summary"]["total_ollama_calls"] > 0
    assert results["caveats"]
    assert results["summary"]["llm_vs_scripted_user"]["llm_assistant"][
        "task_success_rate_delta"
    ] == 0.0

    second = run_llm_user_simulator_evaluation(
        results_path=tmp_path / "phase11_2.json",
        max_turns=6,
        seed=1337,
        client=FakeLLMClient(),
        include_4b_subset=False,
    )
    assert _strip_latency(second["summary"]) == _strip_latency(
        results["summary"]
    )
    assert _strip_latency(second["conversations"]) == _strip_latency(
        results["conversations"]
    )


def test_evaluation_blocked_when_ollama_unavailable(tmp_path):
    results_path = tmp_path / "blocked.json"
    client = FakeLLMClient(
        available=False, availability_error="connection refused"
    )
    results = run_llm_user_simulator_evaluation(
        results_path=results_path,
        max_turns=6,
        seed=1337,
        client=client,
        include_4b_subset=False,
    )
    assert results["available"] is False
    assert "connection refused" in results["error"]
    assert "blocked" in results["verdict"].lower()
    assert results["summary"]["llm_user__llm_assistant"] is None
    assert results["summary"]["llm_user__scripted_assistant"] is None
    assert results["summary"]["scripted_user__llm_assistant"] is None
    baseline = results["summary"]["scripted_user__scripted_policies"]
    assert baseline["conversations"] == 20
    assert baseline["task_successes"] == 10
    assert len(results["conversations"]) == 20
    assert all(not item["used_llm"] for item in results["conversations"])
    assert results_path.exists()


def test_evaluation_handles_mid_run_llm_failure(tmp_path):
    results_path = tmp_path / "failed.json"
    client = FakeLLMClient(fail_after=0)
    results = run_llm_user_simulator_evaluation(
        results_path=results_path,
        max_turns=6,
        seed=1337,
        client=client,
        include_4b_subset=False,
    )
    assert results["available"] is False
    assert "simulated Ollama failure" in results["error"]
    assert results["summary"]["llm_conversations_succeeded"] == 0
    assert results["summary"]["llm_conversations"] == 15
    assert results["summary"]["llm_conversation_errors"]
    assert results["summary"]["scripted_user__scripted_policies"][
        "task_successes"
    ] == 10
    assert any(item["error"] for item in results["conversations"])


def test_evaluation_4b_subset_with_fake_client(tmp_path):
    results = run_llm_user_simulator_evaluation(
        results_path=tmp_path / "subset.json",
        max_turns=6,
        seed=1337,
        client=FakeLLMClient(),
        include_4b_subset=True,
        subset_max_turns=4,
    )
    subset = results["summary"]["subset_4b"]
    assert subset["available"] is True
    assert subset["model"] == "qwen3:4b"
    assert subset["summary"]["conversations"] == 2
    assert subset["summary"]["task_success_rate"] == 1.0
    assert any(
        item["model"] == "qwen3:4b" for item in results["conversations"]
    )


def test_ollama_client_check_available_and_chat_payload():
    client = OllamaClient(host="http://127.0.0.1:11434")

    def fake_request(path, payload=None, method="GET"):
        if path == "/api/tags":
            return {
                "models": [{"name": "qwen3:1.7b"}, {"name": "qwen3:4b"}]
            }
        assert path == "/api/chat"
        assert method == "POST"
        assert payload["model"] == "qwen3:1.7b"
        assert payload["stream"] is False
        assert payload["think"] is False
        assert payload["options"]["temperature"] == 0.2
        assert payload["options"]["seed"] == 1337
        assert payload["options"]["num_predict"] == 96
        assert payload["options"]["num_ctx"] == 2048
        assert payload["options"]["num_gpu"] == 10
        return {
            "message": {"content": "hello"},
            "eval_count": 10,
            "eval_duration": 500_000_000,
            "prompt_eval_count": 20,
        }

    client._request = fake_request
    assert client.check_available("qwen3:1.7b") == (True, None)
    assert client.check_available("qwen3:4b") == (True, None)
    ok, error = client.check_available("missing:1b")
    assert ok is False
    assert "missing:1b" in error
    reply = client.chat(
        [{"role": "user", "content": "hi"}],
        model="qwen3:1.7b",
        temperature=0.2,
        seed=1337,
        max_tokens=96,
        role="user_initial",
        num_ctx=2048,
        num_gpu=10,
    )
    assert reply == "hello"
    call = client.calls[0]
    assert call["ok"] is True
    assert call["role"] == "user_initial"
    assert call["eval_count"] == 10
    assert call["tokens_per_second"] == pytest.approx(20.0)


def test_ollama_client_retries_and_raises(monkeypatch):
    client = OllamaClient(max_retries=1)
    attempts = {"count": 0}

    def failing_request(path, payload=None, method="GET"):
        attempts["count"] += 1
        raise OSError("boom")

    client._request = failing_request
    monkeypatch.setattr(
        "tiny_llm.user_simulator_llm.time.sleep", lambda _: None
    )
    with pytest.raises(OllamaError):
        client.chat([{"role": "user", "content": "hi"}])
    assert attempts["count"] == 2
    assert len(client.calls) == 2
    assert all(not call["ok"] for call in client.calls)
    assert "boom" in client.calls[0]["error"]


def test_clean_reply_helpers():
    assert _clean_reply("<think>secret</think>\nUser: Hello") == "Hello"
    assert _clean_reply('"Hello"') == "Hello"
    assert _clean_reply("```\nHello\n```") == "Hello"
    assert _clean_reply("  ") == ""
    assert _clean_reply("Maya: Hi there", prefixes=("Maya:",)) == "Hi there"


def test_evaluation_checkpoint_resume_skips_completed(tmp_path):
    checkpoint = tmp_path / "checkpoint.jsonl"
    first = run_llm_user_simulator_evaluation(
        results_path=tmp_path / "first.json",
        max_turns=6,
        seed=1337,
        client=FakeLLMClient(),
        include_4b_subset=False,
        checkpoint_path=checkpoint,
    )
    assert checkpoint.exists()
    lines = [
        json.loads(line)
        for line in checkpoint.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 15

    class NoCallClient(FakeLLMClient):
        def chat(self, *args, **kwargs):
            raise AssertionError("chat should not be called on a full checkpoint")

    second = run_llm_user_simulator_evaluation(
        results_path=tmp_path / "second.json",
        max_turns=6,
        seed=1337,
        client=NoCallClient(),
        include_4b_subset=False,
        checkpoint_path=checkpoint,
    )
    assert _strip_latency(second["summary"]) == _strip_latency(first["summary"])
    assert _strip_latency(second["conversations"]) == _strip_latency(
        first["conversations"]
    )


def test_evaluation_checkpoint_retries_errored_conversations(tmp_path):
    checkpoint = tmp_path / "checkpoint.jsonl"
    first = run_llm_user_simulator_evaluation(
        results_path=tmp_path / "first.json",
        max_turns=6,
        seed=1337,
        client=FakeLLMClient(fail_after=0),
        include_4b_subset=False,
        checkpoint_path=checkpoint,
    )
    assert first["available"] is False
    assert checkpoint.exists()
    second = run_llm_user_simulator_evaluation(
        results_path=tmp_path / "second.json",
        max_turns=6,
        seed=1337,
        client=FakeLLMClient(),
        include_4b_subset=False,
        checkpoint_path=checkpoint,
    )
    assert second["available"] is True
    assert second["summary"]["llm_user__llm_assistant"][
        "task_success_rate"
    ] == 1.0


def test_cli_parser_defaults():
    args = build_parser().parse_args([])
    assert args.results == DEFAULT_RESULTS
    assert args.max_turns == 6
    assert args.seed == 1337
    assert args.model == DEFAULT_MODEL
    assert args.scripted_assistant_mode == "drifting"
    assert args.subset_4b is False
    assert args.checkpoint is None
    assert args.verbose is False
    assert args.timeout == 120.0
    assert args.max_retries == 1
    args2 = build_parser().parse_args(
        ["--max-turns", "4", "--subset-4b", "--model", "qwen3:4b"]
    )
    assert args2.max_turns == 4
    assert args2.subset_4b is True
    assert args2.model == "qwen3:4b"
