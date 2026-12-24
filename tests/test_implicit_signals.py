"""Tests for Phase 10 implicit production signals and gateway hooks."""

from __future__ import annotations

import json

import pytest

from tiny_llm.gateway import (
    Gateway,
    GatewayConfig,
    StubGenerator,
)
from tiny_llm.implicit_signals import (
    FEEDBACK_PROBS,
    PROMPT_CATALOG,
    SIGNAL_TYPES,
    ImplicitSignalRecorder,
    SignalConfig,
    SimulatedGenerator,
    build_parser,
    content_jaccard,
    is_copy,
    is_escalation,
    is_retry,
    levenshtein_distance,
    main,
    normalize_text,
    normalized_edit_distance,
    prompt_key,
    run_implicit_signals_benchmark,
    simulate_session_workload,
    token_jaccard,
)
from tiny_llm.observability import Observability


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


def _fast_config(**overrides) -> GatewayConfig:
    defaults = {
        "rate_limit_per_min": 100,
        "token_budget_per_user": 10000,
        "cache_similarity_threshold": 0.9,
        "cache_max_entries": 256,
        "fallback_timeout_s": 5.0,
        "tiny_model_max_chars": 80,
        "seed": 1337,
    }
    defaults.update(overrides)
    return GatewayConfig(**defaults)


# --- text normalization and edit distance ----------------------------------


def test_normalize_text():
    assert normalize_text("Hello,  World!") == "hello world"
    assert normalize_text("  A--B  ") == "a b"
    assert normalize_text("") == ""
    assert normalize_text(None) == ""


def test_levenshtein_distance_basic():
    assert levenshtein_distance("kitten", "sitting") == 3
    assert levenshtein_distance("abc", "abc") == 0
    assert levenshtein_distance("", "abc") == 3
    assert levenshtein_distance("abc", "") == 3
    assert levenshtein_distance("", "") == 0
    assert levenshtein_distance("flaw", "lawn") == 2
    assert levenshtein_distance("abc", "xyz") == 3
    assert levenshtein_distance("abc", "ab") == 1
    assert levenshtein_distance("ab", "abc") == 1


def test_levenshtein_distance_is_symmetric():
    pairs = [("kitten", "sitting"), ("abc", "xyz"), ("", "abc")]
    for left, right in pairs:
        assert levenshtein_distance(left, right) == levenshtein_distance(
            right, left
        )


def test_normalized_edit_distance_basic():
    assert normalized_edit_distance("abc", "abc") == 0.0
    assert normalized_edit_distance("", "") == 0.0
    assert normalized_edit_distance("abc", "") == 1.0
    assert normalized_edit_distance("", "abc") == 1.0
    assert normalized_edit_distance("abcd", "abce") == pytest.approx(0.25)
    assert normalized_edit_distance(
        "Hello,  World!", "hello world"
    ) == 0.0
    assert normalized_edit_distance("a", "b") == 1.0
    assert 0.0 <= normalized_edit_distance("kitten", "sitting") <= 1.0


def test_normalized_edit_distance_no_normalize():
    assert normalized_edit_distance("A", "a", normalize=False) == 1.0
    assert normalized_edit_distance("a b", "a  b", normalize=False) == 0.25


def test_token_and_content_jaccard():
    assert token_jaccard("a b c", "b c d") == pytest.approx(0.5)
    assert token_jaccard("", "") == 1.0
    assert token_jaccard("a", "") == 0.0
    assert content_jaccard("What is a cat?", "What is a dog?") == 0.0
    assert content_jaccard(
        "Explain why the sky is blue.", "Why is the sky blue?"
    ) == pytest.approx(2 / 3)
    assert content_jaccard("", "") == 0.0
    assert content_jaccard("cat", "") == 0.0


# --- retry, escalation, copy, prompt key -----------------------------------


def test_is_retry_exact_and_normalized():
    assert is_retry("What is a cat?", "What is a cat?") is True
    assert is_retry("What is a cat?", "what is a cat") is True
    assert is_retry("What is a cat?", "  WHAT IS A CAT?  ") is True
    assert is_retry("", "What is a cat?") is False
    assert is_retry("What is a cat?", "") is False


def test_is_retry_paraphrase_and_cues():
    assert is_retry(
        "Explain why the sky is blue.", "Why is the sky blue?"
    ) is True
    assert is_retry(
        "What is a cat?", "Please try again: What is a cat?"
    ) is True
    assert is_retry("What is a cat?", "What is a cat? Please explain.") is True
    assert is_retry("What is a cat?", "What is a dog?") is False
    assert is_retry("What is 12 * 7?", "What is 12 * 8?") is False
    assert is_retry(
        "What is a cat?", "Tell me about the little dragon."
    ) is False


def test_is_escalation():
    assert is_escalation("I want to talk to a human agent.") is True
    assert is_escalation("Can I speak to a supervisor?") is True
    assert is_escalation("Please escalate this issue.") is True
    assert is_escalation("Connect me with customer support.") is True
    assert is_escalation("What is a cat?") is False
    assert is_escalation("What is an agent?") is False
    assert is_escalation("") is False


def test_is_copy():
    answer = "A cat is a small furry animal."
    assert is_copy(answer, None) is True
    assert is_copy(answer, answer) is True
    assert is_copy(answer, "A cat is a small furry animal!") is True
    assert is_copy(answer, "Completely different text.") is False
    assert is_copy("", "") is False
    assert is_copy(answer, "") is False


def test_prompt_key_strips_retry_wrappers():
    assert prompt_key("What is a cat?") == "what is a cat"
    assert (
        prompt_key("Please try again: What is a cat?")
        == "what is a cat"
    )
    assert (
        prompt_key("What is a cat? Please explain.")
        == "what is a cat"
    )
    assert (
        prompt_key("Retry: Please try again: What is a cat?")
        == "what is a cat"
    )
    assert prompt_key("") == ""


# --- SignalConfig ----------------------------------------------------------


def test_signal_config_defaults_and_clamping():
    config = SignalConfig()
    assert config.retry_threshold == 0.5
    assert config.edit_accept_threshold == 0.25
    assert config.copy_similarity_threshold == 0.9
    assert config.abandonment_timeout_s == 300.0
    assert config.pending_quality == 0.5
    assert config.implicit_accept_quality == 0.8
    assert config.seed == 1337
    clamped = SignalConfig(
        retry_threshold=2.0,
        edit_accept_threshold=-1.0,
        copy_similarity_threshold=5.0,
        abandonment_timeout_s=-5.0,
        pending_quality=2.0,
        implicit_accept_quality=-1.0,
        seed="7",
    )
    assert clamped.retry_threshold == 1.0
    assert clamped.edit_accept_threshold == 0.0
    assert clamped.copy_similarity_threshold == 1.0
    assert clamped.abandonment_timeout_s == 0.0
    assert clamped.pending_quality == 1.0
    assert clamped.implicit_accept_quality == 0.0
    assert clamped.seed == 7


# --- ImplicitSignalRecorder ------------------------------------------------


def test_recorder_copy_accept_edit_retry_abandon_escalation():
    clock = FakeClock()
    recorder = ImplicitSignalRecorder(SignalConfig(), clock=clock)
    turn1 = recorder.record_turn(
        "s1", "u", "What is a cat?", "A cat is a small animal.", timestamp=0
    )
    recorder.record_feedback(
        "s1", "copy", copied_text="A cat is a small animal.", timestamp=1
    )
    assert turn1.signals == ["copy"]
    assert turn1.accepted is True
    assert turn1.outcome == "accepted"
    assert turn1.quality_proxy == 1.0

    turn2 = recorder.record_turn(
        "s1", "u", "What is a dog?", "A dog is a loyal friend.", timestamp=2
    )
    edited = "A dog is a loyal friend. (edited)"
    recorder.record_feedback("s1", "edit", edited_text=edited, timestamp=3)
    expected_distance = normalized_edit_distance(
        "A dog is a loyal friend.", edited
    )
    assert turn2.signals == ["edit"]
    assert turn2.edit_distance == levenshtein_distance(
        normalize_text("A dog is a loyal friend."), normalize_text(edited)
    )
    assert turn2.normalized_edit_distance == pytest.approx(
        expected_distance
    )
    assert expected_distance <= 0.25
    assert turn2.accepted is True
    assert turn2.outcome == "accepted_with_edit"
    assert turn2.quality_proxy == pytest.approx(1.0 - expected_distance)

    turn3 = recorder.record_turn(
        "s1", "u", "What is a bird?", "A bird can fly.", timestamp=4
    )
    recorder.record_feedback("s1", "retry", timestamp=5)
    assert turn3.signals == ["retry"]
    assert turn3.outcome == "retried"
    assert turn3.accepted is False
    assert turn3.quality_proxy == 0.0

    turn4 = recorder.record_turn(
        "s1", "u", "What is a fish?", "A fish swims.", timestamp=6
    )
    recorder.record_feedback("s1", "escalation", timestamp=7)
    assert turn4.signals == ["escalation"]
    assert turn4.outcome == "escalated"
    assert turn4.quality_proxy == 0.0

    turn5 = recorder.record_turn(
        "s1", "u", "What is a tree?", "A tree is tall.", timestamp=8
    )
    assert recorder.finalize_session("s1", timestamp=9) is True
    assert turn5.signals == ["abandon"]
    assert turn5.outcome == "abandoned"
    assert turn5.quality_proxy == 0.0

    snapshot = recorder.snapshot()
    assert snapshot["requests"] == 5
    assert snapshot["retry_count"] == 1
    assert snapshot["retry_rate"] == pytest.approx(0.2)
    assert snapshot["edit_count"] == 1
    assert snapshot["edit_distance_mean"] == pytest.approx(
        expected_distance, abs=1e-6
    )
    assert snapshot["edit_accept_count"] == 1
    assert snapshot["edit_accept_rate"] == 1.0
    assert snapshot["copy_count"] == 1
    assert snapshot["accept_count"] == 0
    assert snapshot["acceptance_count"] == 2
    assert snapshot["acceptance_rate"] == pytest.approx(0.4)
    assert snapshot["abandonment_count"] == 1
    assert snapshot["abandonment_rate"] == pytest.approx(0.2)
    assert snapshot["escalation_count"] == 1
    assert snapshot["escalation_rate"] == pytest.approx(0.2)
    assert snapshot["pending_count"] == 0
    expected_quality = (
        1.0 + (1.0 - expected_distance) + 0.0 + 0.0 + 0.0
    ) / 5
    assert snapshot["quality_proxy"] == pytest.approx(
        expected_quality, abs=1e-6
    )
    assert snapshot["event_count"] == 5
    assert [event["signal"] for event in recorder.events] == [
        "copy",
        "edit",
        "retry",
        "escalation",
        "abandon",
    ]


def test_recorder_heavy_edit_not_accepted():
    recorder = ImplicitSignalRecorder(SignalConfig())
    turn = recorder.record_turn(
        "s1", "u", "What is a cat?", "A cat is a small animal."
    )
    edited = "Completely different text about spaceships and planets."
    recorder.record_feedback("s1", "edit", edited_text=edited)
    distance = normalized_edit_distance("A cat is a small animal.", edited)
    assert distance > 0.25
    assert turn.normalized_edit_distance == pytest.approx(distance)
    assert turn.accepted is False
    assert turn.outcome == "edited"
    assert turn.quality_proxy == pytest.approx(1.0 - distance)
    snapshot = recorder.snapshot()
    assert snapshot["acceptance_rate"] == 0.0
    assert snapshot["edit_accept_count"] == 0
    assert snapshot["edit_distance_mean"] == pytest.approx(
        distance, abs=1e-6
    )


def test_recorder_implicit_retry_on_next_query():
    recorder = ImplicitSignalRecorder(SignalConfig())
    first = recorder.record_turn(
        "s1", "u", "What is a cat?", "A cat is a small animal."
    )
    second = recorder.record_turn(
        "s1",
        "u",
        "Please try again: What is a cat?",
        "A cat is a small pet.",
    )
    assert first.signals == ["retry"]
    assert first.outcome == "retried"
    assert first.quality_proxy == 0.0
    assert second.signals == []
    assert second.outcome == "pending"
    assert recorder.finalize_session("s1") is True
    assert second.signals == ["abandon"]
    snapshot = recorder.snapshot()
    assert snapshot["retry_count"] == 1
    assert snapshot["abandonment_count"] == 1
    assert snapshot["retry_rate"] == pytest.approx(0.5)
    assert snapshot["abandonment_rate"] == pytest.approx(0.5)


def test_recorder_implicit_escalation_on_next_query():
    recorder = ImplicitSignalRecorder(SignalConfig())
    first = recorder.record_turn(
        "s1", "u", "What is a cat?", "A cat is a small animal."
    )
    second = recorder.record_turn(
        "s1",
        "u",
        "I want to talk to a human agent.",
        "Connecting you with support.",
    )
    assert first.signals == ["escalation"]
    assert first.outcome == "escalated"
    assert first.quality_proxy == 0.0
    assert second.signals == []
    assert recorder.finalize_session("s1") is True
    assert second.signals == ["abandon"]
    snapshot = recorder.snapshot()
    assert snapshot["escalation_count"] == 1
    assert snapshot["abandonment_count"] == 1


def test_recorder_implicit_accept_when_moving_on():
    recorder = ImplicitSignalRecorder(SignalConfig())
    first = recorder.record_turn(
        "s1", "u", "What is a cat?", "A cat is a small animal."
    )
    second = recorder.record_turn(
        "s1", "u", "What is a dog?", "A dog is a loyal friend."
    )
    assert first.signals == ["accept"]
    assert first.outcome == "accepted"
    assert first.accepted is True
    assert first.quality_proxy == pytest.approx(0.8)
    assert first.signal_metadata[0]["implicit"] is True
    assert first.signal_metadata[0]["reason"] == "moved_on"
    assert second.signals == []
    recorder.finalize_session("s1")
    snapshot = recorder.snapshot()
    assert snapshot["acceptance_count"] == 1
    assert snapshot["implicit_accept_count"] == 1
    assert snapshot["explicit_accept_count"] == 0
    assert snapshot["abandonment_count"] == 1


def test_recorder_timeout_abandonment():
    recorder = ImplicitSignalRecorder(
        SignalConfig(abandonment_timeout_s=10.0)
    )
    first = recorder.record_turn(
        "s1", "u", "What is a cat?", "A cat is a small animal.", timestamp=0
    )
    second = recorder.record_turn(
        "s1", "u", "What is a dog?", "A dog is a loyal friend.", timestamp=20
    )
    assert first.signals == ["abandon"]
    assert first.signal_metadata[0]["reason"] == "timeout"
    assert first.signal_metadata[0]["gap_s"] == pytest.approx(20.0)
    assert second.signals == []
    recorder.finalize_session("s1", timestamp=21)
    assert second.signals == ["abandon"]
    snapshot = recorder.snapshot()
    assert snapshot["abandonment_count"] == 2
    assert snapshot["abandonment_rate"] == 1.0


def test_recorder_finalize_session_no_pending():
    recorder = ImplicitSignalRecorder(SignalConfig())
    recorder.record_turn("s1", "u", "What is a cat?", "A cat.")
    recorder.record_feedback("s1", "accept")
    assert recorder.finalize_session("s1") is False
    assert recorder.finalize_session("s1") is False
    assert recorder.finalize_session("missing") is False


def test_recorder_finalize_all():
    recorder = ImplicitSignalRecorder(SignalConfig())
    recorder.record_turn("s1", "u", "What is a cat?", "A cat.")
    recorder.record_turn("s2", "u", "What is a dog?", "A dog.")
    assert recorder.finalize_all() == 2
    assert recorder.finalize_all() == 0
    snapshot = recorder.snapshot()
    assert snapshot["abandonment_count"] == 2
    assert snapshot["pending_count"] == 0


def test_recorder_invalid_feedback_raises():
    recorder = ImplicitSignalRecorder(SignalConfig())
    with pytest.raises(ValueError, match="unknown signal_type"):
        recorder.record_feedback("s1", "thumbs_up")
    with pytest.raises(ValueError, match="no pending turn"):
        recorder.record_feedback("s1", "accept")
    recorder.record_turn("s1", "u", "What is a cat?", "A cat.")
    with pytest.raises(ValueError, match="edited_text is required"):
        recorder.record_feedback("s1", "edit")


def test_recorder_multiple_signals_worst_wins():
    recorder = ImplicitSignalRecorder(SignalConfig())
    turn = recorder.record_turn(
        "s1", "u", "What is a cat?", "A cat is a small animal."
    )
    recorder.record_feedback("s1", "copy", copied_text="A cat is a small animal.")
    recorder.record_feedback("s1", "retry")
    assert turn.signals == ["copy", "retry"]
    assert turn.outcome == "retried"
    assert turn.accepted is False
    assert turn.quality_proxy == 0.0


def test_recorder_copy_low_similarity_quality():
    recorder = ImplicitSignalRecorder(SignalConfig())
    turn = recorder.record_turn(
        "s1", "u", "What is a cat?", "A cat is a small animal."
    )
    recorder.record_feedback(
        "s1", "copy", copied_text="Completely unrelated text."
    )
    assert turn.signals == ["copy"]
    assert turn.outcome == "accepted"
    assert turn.accepted is True
    assert turn.quality_proxy == pytest.approx(0.5)
    assert turn.signal_metadata[0]["matched"] is False


def test_recorder_escalation_query_without_previous_turn():
    recorder = ImplicitSignalRecorder(SignalConfig())
    turn = recorder.record_turn(
        "s1",
        "u",
        "I want to talk to a human agent.",
        "Connecting you with support.",
    )
    assert turn.signals == ["escalation"]
    assert turn.outcome == "escalated"
    assert turn.quality_proxy == 0.0
    snapshot = recorder.snapshot()
    assert snapshot["escalation_count"] == 1
    assert snapshot["escalation_rate"] == 1.0


def test_recorder_per_prompt_quality_proxy():
    recorder = ImplicitSignalRecorder(SignalConfig())
    recorder.record_turn(
        "s1", "u", "What is a cat?", "A cat is a small animal."
    )
    recorder.record_feedback(
        "s1", "copy", copied_text="A cat is a small animal."
    )
    recorder.record_turn(
        "s1",
        "u",
        "Please try again: What is a cat?",
        "A cat is a small pet.",
    )
    recorder.record_feedback("s1", "retry")
    recorder.record_turn(
        "s2", "u", "What is a dog?", "A dog is a loyal friend."
    )
    recorder.record_feedback("s2", "accept")
    snapshot = recorder.snapshot()
    rows = {row["prompt_key"]: row for row in snapshot["per_prompt"]}
    assert set(rows) == {"what is a cat", "what is a dog"}
    cat_row = rows["what is a cat"]
    assert cat_row["requests"] == 2
    assert cat_row["copy_count"] == 1
    assert cat_row["retry_count"] == 1
    assert cat_row["acceptance_count"] == 1
    assert cat_row["quality_proxy"] == pytest.approx(0.5)
    dog_row = rows["what is a dog"]
    assert dog_row["requests"] == 1
    assert dog_row["quality_proxy"] == pytest.approx(1.0)
    assert snapshot["per_prompt"][0]["prompt_key"] == "what is a dog"


def test_recorder_snapshot_events_and_reset():
    recorder = ImplicitSignalRecorder(SignalConfig())
    recorder.record_turn("s1", "u", "What is a cat?", "A cat.")
    recorder.record_feedback("s1", "accept")
    snapshot = recorder.snapshot()
    assert snapshot["event_count"] == 1
    event = snapshot["events"][0]
    assert event["event_id"] == 1
    assert event["signal"] == "accept"
    assert event["implicit"] is False
    assert event["session_id"] == "s1"
    assert recorder.pending_turn("s1") is not None
    assert len(recorder.turns_for_session("s1")) == 1
    assert recorder.turns_for_session("missing") == []
    recorder.reset()
    assert recorder.turns == []
    assert recorder.events == []
    assert recorder.snapshot()["requests"] == 0


# --- gateway hooks ---------------------------------------------------------


def test_gateway_hook_records_turn_and_feedback():
    recorder = ImplicitSignalRecorder(SignalConfig())
    stub = StubGenerator(
        answer="A cat is a small animal.",
        prompt_tokens=4,
        completion_tokens=6,
    )
    gateway = Gateway(
        stub, config=_fast_config(), signal_recorder=recorder
    )
    result = gateway.handle(
        "u1", "What is a cat?", max_new_tokens=8, session_id="s1"
    )
    assert set(result) == {
        "user_id",
        "query",
        "route",
        "answer",
        "cached",
        "rate_limited",
        "budget_exceeded",
        "fallback_used",
        "error",
        "usage",
        "trace_id",
        "latency_ms",
    }
    assert len(recorder.turns) == 1
    turn = recorder.turns[0]
    assert turn.session_id == "s1"
    assert turn.user_id == "u1"
    assert turn.query == "What is a cat?"
    assert turn.answer == "A cat is a small animal."
    assert turn.route == "tiny_model"
    assert turn.status == "ok"
    assert turn.trace_id == result["trace_id"]
    assert turn.metadata["cached"] is False
    assert gateway.record_feedback(
        "s1", "copy", copied_text=result["answer"]
    ) is True
    assert recorder.snapshot()["acceptance_rate"] == 1.0
    assert gateway.finalize_session("s1") is False


def test_gateway_without_recorder_feedback_returns_false():
    stub = StubGenerator(prompt_tokens=2, completion_tokens=2)
    gateway = Gateway(stub, config=_fast_config())
    assert gateway.signal_recorder is None
    assert gateway.record_feedback("s1", "accept") is False
    assert gateway.finalize_session("s1") is False
    result = gateway.handle("u", "What is a cat?", max_new_tokens=4)
    assert result["route"] == "tiny_model"


def test_gateway_hook_records_rate_limited_turn():
    recorder = ImplicitSignalRecorder(SignalConfig())
    stub = StubGenerator(prompt_tokens=2, completion_tokens=2)
    gateway = Gateway(
        stub,
        config=_fast_config(rate_limit_per_min=1),
        signal_recorder=recorder,
    )
    first = gateway.handle("u", "q1", max_new_tokens=4, session_id="s1")
    second = gateway.handle("u", "q2", max_new_tokens=4, session_id="s1")
    assert first["rate_limited"] is False
    assert second["rate_limited"] is True
    assert len(recorder.turns) == 2
    assert recorder.turns[1].status == "rate_limited"
    assert recorder.turns[1].route == "rate_limited"
    assert recorder.turns[1].metadata["rate_limited"] is True


def test_gateway_session_id_in_trace_attributes():
    obs = Observability()
    stub = StubGenerator(prompt_tokens=2, completion_tokens=2)
    gateway = Gateway(stub, config=_fast_config(), observability=obs)
    result = gateway.handle(
        "u", "What is a cat?", max_new_tokens=4, session_id="s1"
    )
    trace = obs.tracer.get_trace(result["trace_id"])
    assert trace["spans"][0]["attributes"]["session_id"] == "s1"
    result2 = gateway.handle("u", "What is a dog?", max_new_tokens=4)
    trace2 = obs.tracer.get_trace(result2["trace_id"])
    assert "session_id" not in trace2["spans"][0]["attributes"]


# --- simulation ------------------------------------------------------------


def test_simulated_generator_deterministic():
    generator = SimulatedGenerator()
    first = generator.generate("What is a cat?")
    second = generator.generate("Please try again: What is a cat?")
    assert first.text == second.text
    assert "cat" in first.text.lower()
    assert generator.calls == 2
    assert first.prompt_tokens >= 1
    assert first.completion_tokens >= 1


def test_feedback_probs_are_valid():
    actions = {
        "copy",
        "accept",
        "light_edit",
        "heavy_edit",
        "retry",
        "implicit_retry",
        "escalation",
        "abandon",
        "implicit_accept",
    }
    for tier, probs in FEEDBACK_PROBS.items():
        assert set(probs) == actions
        assert sum(probs.values()) == pytest.approx(1.0)
        assert all(value >= 0.0 for value in probs.values())
    assert {spec.tier for spec in PROMPT_CATALOG} == {
        "good",
        "medium",
        "poor",
    }


def test_simulate_session_workload_deterministic():
    first = simulate_session_workload(
        num_sessions=6, turns_per_session=3, seed=7
    )
    second = simulate_session_workload(
        num_sessions=6, turns_per_session=3, seed=7
    )
    first_snapshot = first["snapshot"]
    second_snapshot = second["snapshot"]
    for key in (
        "requests",
        "retry_count",
        "retry_rate",
        "edit_count",
        "edit_distance_mean",
        "acceptance_count",
        "acceptance_rate",
        "abandonment_count",
        "abandonment_rate",
        "escalation_count",
        "escalation_rate",
        "quality_proxy",
        "pending_count",
        "outcomes",
        "signal_counts",
    ):
        assert first_snapshot[key] == second_snapshot[key]
    assert first_snapshot["per_prompt"] == second_snapshot["per_prompt"]
    assert first_snapshot["per_session"] == second_snapshot["per_session"]
    assert first_snapshot["pending_count"] == 0
    assert first_snapshot["requests"] > 0
    assert 0.0 <= first_snapshot["acceptance_rate"] <= 1.0
    assert 0.0 <= first_snapshot["retry_rate"] <= 1.0
    assert 0.0 <= first_snapshot["abandonment_rate"] <= 1.0
    assert 0.0 <= first_snapshot["escalation_rate"] <= 1.0
    assert 0.0 <= first_snapshot["quality_proxy"] <= 1.0


def test_run_implicit_signals_benchmark_schema_and_file(tmp_path):
    results_path = tmp_path / "implicit.json"
    results = run_implicit_signals_benchmark(
        num_sessions=8,
        turns_per_session=3,
        seed=7,
        results_path=str(results_path),
    )
    assert results_path.exists()
    assert json.loads(results_path.read_text(encoding="utf-8")) == results
    assert set(results) == {
        "verdict",
        "summary",
        "config",
        "signal_model",
        "metrics",
        "per_prompt",
        "sessions",
        "events_sample",
        "event_count",
        "gateway",
        "caveats",
    }
    summary = results["summary"]
    assert summary["sessions"] == 8
    assert summary["requests"] > 0
    assert 0.0 <= summary["retry_rate"] <= 1.0
    assert 0.0 <= summary["acceptance_rate"] <= 1.0
    assert 0.0 <= summary["abandonment_rate"] <= 1.0
    assert 0.0 <= summary["escalation_rate"] <= 1.0
    assert 0.0 <= summary["edit_distance_mean"] <= 1.0
    assert 0.0 <= summary["overall_quality_proxy"] <= 1.0
    assert summary["prompts"] == len(results["per_prompt"])
    assert len(results["sessions"]) == 8
    assert len(results["events_sample"]) <= 20
    assert results["event_count"] >= len(results["events_sample"])
    assert results["gateway"]["requests"] == summary["requests"]
    assert "Simulated" in results["verdict"]
    assert results["signal_model"]["signals"] == list(SIGNAL_TYPES)
    assert results["caveats"]


def test_run_implicit_signals_benchmark_real_pipeline_once(tmp_path):
    results_path = tmp_path / "implicit_default.json"
    results = run_implicit_signals_benchmark(
        results_path=str(results_path)
    )
    summary = results["summary"]
    assert summary["sessions"] == 24
    assert summary["requests"] > 0
    assert summary["prompts"] == len(PROMPT_CATALOG)
    assert results["event_count"] > 0
    tiers = {row["tier"] for row in results["per_prompt"]}
    assert tiers == {"good", "medium", "poor"}
    by_tier: dict[str, list[float]] = {}
    for row in results["per_prompt"]:
        by_tier.setdefault(row["tier"], []).append(row["quality_proxy"])
    good_mean = sum(by_tier["good"]) / len(by_tier["good"])
    poor_mean = sum(by_tier["poor"]) / len(by_tier["poor"])
    assert good_mean > poor_mean
    assert results_path.exists()


def test_run_implicit_signals_benchmark_invalid_args(tmp_path):
    with pytest.raises(ValueError):
        run_implicit_signals_benchmark(
            num_sessions=0, results_path=str(tmp_path / "x.json")
        )
    with pytest.raises(ValueError):
        run_implicit_signals_benchmark(
            turns_per_session=0, results_path=str(tmp_path / "x.json")
        )
    with pytest.raises(ValueError):
        run_implicit_signals_benchmark(
            max_new_tokens=0, results_path=str(tmp_path / "x.json")
        )


# --- CLI -------------------------------------------------------------------


def test_build_parser_defaults():
    args = build_parser().parse_args([])
    assert args.sessions == 24
    assert args.turns == 4
    assert args.seed == 1337
    assert args.max_new_tokens == 16
    assert (
        args.results
        == "reports/phase10_implicit_signals_results.json"
    )


def test_build_parser_custom_args():
    args = build_parser().parse_args(
        [
            "--sessions",
            "12",
            "--turns",
            "5",
            "--seed",
            "9",
            "--max-new-tokens",
            "32",
            "--results",
            "out/implicit.json",
        ]
    )
    assert args.sessions == 12
    assert args.turns == 5
    assert args.seed == 9
    assert args.max_new_tokens == 32
    assert args.results == "out/implicit.json"


def test_main_writes_results_and_prints_summary(tmp_path, capsys):
    results_path = tmp_path / "implicit.json"
    code = main(
        [
            "--sessions",
            "4",
            "--turns",
            "2",
            "--seed",
            "7",
            "--results",
            str(results_path),
        ]
    )
    assert code == 0
    output = capsys.readouterr().out
    assert str(results_path) in output
    assert "retry_rate" in output
    assert "acceptance_rate" in output
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["summary"]["sessions"] == 4


def test_main_invalid_sessions_exits(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "--sessions",
                "0",
                "--results",
                str(tmp_path / "bad.json"),
            ]
        )
    assert "num_sessions must be positive" in str(excinfo.value)
