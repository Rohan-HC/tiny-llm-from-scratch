"""Tests for the Phase 10 multi-turn user simulator."""

from __future__ import annotations

import json

import pytest

from tiny_llm.user_simulator import (
    Goal,
    Persona,
    ScriptedPolicyAssistant,
    ScriptedTurn,
    SimulatedUser,
    build_default_scenario,
    check_constraints,
    detect_goal_components,
    main,
    run_dialogue,
    run_user_simulator_evaluation,
)


def test_check_constraints_detects_each_violation():
    persona = Persona(
        name="Maya",
        role="traveler",
        background="test",
        max_words=10,
        forbidden_terms=("flight", "hotel"),
        no_emoji=True,
        budget_cap_gbp=600.0,
    )
    clean = "Day 1: walk. Day 2: museum. Day 3: park."
    assert check_constraints(clean, persona) == []

    long_reply = " ".join(["word"] * 11)
    violations = check_constraints(long_reply, persona)
    assert [v["constraint"] for v in violations] == ["max_words"]

    forbidden = "Book a flight and a hotel."
    violations = check_constraints(forbidden, persona)
    assert [v["constraint"] for v in violations] == ["forbidden_terms"]
    assert "flight" in violations[0]["detail"]
    assert "hotel" in violations[0]["detail"]

    emoji = "Day 1: walk 😊"
    violations = check_constraints(emoji, persona)
    assert [v["constraint"] for v in violations] == ["no_emoji"]

    over_budget = "Budget: £750 total."
    violations = check_constraints(over_budget, persona)
    assert [v["constraint"] for v in violations] == ["budget_cap"]

    combined = "Book a flight 😊 " + " ".join(["word"] * 12) + " £900"
    names = {v["constraint"] for v in check_constraints(combined, persona)}
    assert names == {"max_words", "forbidden_terms", "no_emoji", "budget_cap"}


def test_detect_goal_components():
    goal = Goal(
        description="trip",
        components=("itinerary", "budget", "packing_list"),
        budget_cap_gbp=600.0,
    )
    assert detect_goal_components(
        "Day 1: walk. Day 2: museum. Day 3: park.", goal
    ) == {"itinerary"}
    assert detect_goal_components(
        "Budget: £540 total for two.", goal
    ) == {"budget"}
    assert detect_goal_components(
        "Packing list: passport, adapter, sneakers.", goal
    ) == {"packing_list"}
    assert detect_goal_components(
        "You can pack light for the trip.", goal
    ) == set()
    assert detect_goal_components(
        "Budget: £750 total.", goal
    ) == set()
    all_three = (
        "Day 1: walk. Day 2: museum. Day 3: park. "
        "Budget: £540 total. Packing list: passport, adapter, sneakers."
    )
    assert detect_goal_components(all_three, goal) == {
        "itinerary",
        "budget",
        "packing_list",
    }


def test_simulated_user_scripted_turns_and_corrections():
    persona, goal, scripted_turns, corrections = build_default_scenario()
    user = SimulatedUser(
        persona=persona,
        goal=goal,
        scripted_turns=scripted_turns,
        corrections=corrections,
        max_turns=8,
    )
    first = user.initial_turn()
    assert first.kind == "initial"
    assert "Lisbon" in first.text
    second = user.next_scripted_turn()
    assert second.kind == "follow_up"
    assert "budget" in second.text.lower()
    assert user.correction_available("max_words") is True
    correction = user.issue_correction("max_words")
    assert "40 words" in correction
    assert user.correction_available("max_words") is False
    with pytest.raises(ValueError):
        user.issue_correction("max_words")
    with pytest.raises(ValueError):
        user.issue_correction("unknown_constraint")
    user.reset()
    assert user.correction_available("max_words") is True
    assert user.initial_turn().kind == "initial"


def test_run_dialogue_compliant_policy():
    persona, goal, scripted_turns, corrections = build_default_scenario()
    user = SimulatedUser(
        persona, goal, scripted_turns, corrections, max_turns=8
    )
    assistant = ScriptedPolicyAssistant("compliant")
    result = run_dialogue(assistant, user)
    assert result["task_success"] is True
    assert result["goal_complete"] is True
    assert result["components_delivered"] == [
        "budget",
        "itinerary",
        "packing_list",
    ]
    assert result["total_turns"] == 3
    assert result["turns_to_completion"] == 3
    assert result["turns_to_success"] == 3
    assert result["constraint_violations_total"] == 0
    assert result["violating_turns"] == 0
    assert result["corrections_issued"] == 0
    assert result["corrections_recovered"] == 0
    assert result["recovery_rate"] is None
    assert result["first_violation_turn"] is None
    assert result["final_reply_violations"] == []
    assert [turn["user_kind"] for turn in result["turns"]] == [
        "initial",
        "follow_up",
        "follow_up",
    ]


def test_run_dialogue_drifting_policy_detects_drift_and_recovery():
    persona, goal, scripted_turns, corrections = build_default_scenario()
    user = SimulatedUser(
        persona, goal, scripted_turns, corrections, max_turns=8
    )
    assistant = ScriptedPolicyAssistant("drifting")
    result = run_dialogue(assistant, user)
    assert result["task_success"] is True
    assert result["goal_complete"] is True
    assert result["turns_to_completion"] == 4
    assert result["turns_to_success"] == 4
    assert result["constraint_violations_total"] == 2
    assert result["violating_turns"] == 1
    assert result["first_violation_turn"] == 2
    assert result["violations_by_constraint"] == {
        "forbidden_terms": 1,
        "max_words": 1,
    }
    assert result["corrections_issued"] == 1
    assert result["corrections_recovered"] == 1
    assert result["recovery_rate"] == 1.0
    assert result["unresolved_corrections"] == 0
    assert result["correction_events"][0]["constraint"] == "max_words"
    assert result["correction_events"][0]["recovered"] is True
    assert result["turns"][1]["user_kind"] == "follow_up"
    assert result["turns"][2]["user_kind"] == "correction"
    assert result["turns"][2]["violation_constraints"] == []


def test_run_dialogue_stubborn_policy_does_not_recover():
    persona, goal, scripted_turns, corrections = build_default_scenario()
    user = SimulatedUser(
        persona, goal, scripted_turns, corrections, max_turns=8
    )
    assistant = ScriptedPolicyAssistant("stubborn")
    result = run_dialogue(assistant, user)
    assert result["task_success"] is False
    assert result["goal_complete"] is True
    assert result["turns_to_completion"] == 5
    assert result["turns_to_success"] is None
    assert result["corrections_issued"] == 2
    assert result["corrections_recovered"] == 0
    assert result["recovery_rate"] == 0.0
    assert result["unresolved_corrections"] == 2
    assert result["constraint_violations_total"] >= 4
    assert all(
        not event["recovered"] for event in result["correction_events"]
    )


def test_run_dialogue_partial_policy_fails_goal():
    persona, goal, scripted_turns, corrections = build_default_scenario()
    user = SimulatedUser(
        persona, goal, scripted_turns, corrections, max_turns=8
    )
    assistant = ScriptedPolicyAssistant("partial")
    result = run_dialogue(assistant, user)
    assert result["task_success"] is False
    assert result["goal_complete"] is False
    assert result["components_missing"] == ["packing_list"]
    assert result["turns_to_completion"] is None
    assert result["turns_to_success"] is None
    assert result["constraint_violations_total"] == 0
    assert result["corrections_issued"] == 0
    assert result["total_turns"] == 5


def test_run_dialogue_emoji_policy_recovers():
    persona, goal, scripted_turns, corrections = build_default_scenario()
    user = SimulatedUser(
        persona, goal, scripted_turns, corrections, max_turns=8
    )
    assistant = ScriptedPolicyAssistant("emoji_drifter")
    result = run_dialogue(assistant, user)
    assert result["task_success"] is True
    assert result["goal_complete"] is True
    assert result["turns_to_completion"] == 4
    assert result["turns_to_success"] == 4
    assert result["violations_by_constraint"] == {"no_emoji": 1}
    assert result["corrections_issued"] == 1
    assert result["corrections_recovered"] == 1
    assert result["recovery_rate"] == 1.0
    assert result["turns"][0]["violation_constraints"] == ["no_emoji"]
    assert result["turns"][1]["violation_constraints"] == []


def test_scripted_policy_assistant_rejects_unknown_mode():
    with pytest.raises(ValueError):
        ScriptedPolicyAssistant("unknown")


def test_run_user_simulator_evaluation_tiny_and_deterministic(tmp_path):
    results_path = tmp_path / "user_sim.json"
    results = run_user_simulator_evaluation(
        results_path=results_path, max_turns=8, seed=1337
    )
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == results
    assert results["verdict"]
    summary = results["summary"]
    assert summary["policies_evaluated"] == 5
    assert summary["policies_succeeded"] == 3
    assert summary["task_success_rate"] == pytest.approx(0.6)
    assert summary["compliant_task_success"] is True
    assert summary["drifting_task_success"] is True
    assert summary["stubborn_task_success"] is False
    assert summary["partial_task_success"] is False
    assert summary["emoji_drifter_task_success"] is True
    assert summary["drifting_recovery_rate"] == 1.0
    assert summary["stubborn_recovery_rate"] == 0.0
    assert summary["emoji_drifter_recovery_rate"] == 1.0
    assert summary["corrections_issued"] == 4
    assert summary["corrections_recovered"] == 2
    assert summary["overall_recovery_rate"] == pytest.approx(0.5)
    assert summary["drift_detected"] is True
    assert summary["recovery_detected"] is True
    assert summary["mean_turns_to_completion"] == pytest.approx(4.0)
    assert summary["mean_turns_to_success"] == pytest.approx(11 / 3)
    assert set(results["policies"]) == set(ScriptedPolicyAssistant.MODES)
    assert results["persona"]["name"] == "Maya"
    assert results["goal"]["components"] == [
        "itinerary",
        "budget",
        "packing_list",
    ]
    assert results["caveats"]

    second_path = tmp_path / "user_sim_2.json"
    second = run_user_simulator_evaluation(
        results_path=second_path, max_turns=8, seed=1337
    )
    assert second["summary"] == results["summary"]
    assert second["policies"] == results["policies"]


def test_main_cli_tiny(tmp_path):
    results_path = tmp_path / "cli.json"
    code = main(
        ["--results", str(results_path), "--max-turns", "8", "--seed", "1337"]
    )
    assert code == 0
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded["summary"]["policies_evaluated"] == 5
    assert loaded["summary"]["policies_succeeded"] == 3
