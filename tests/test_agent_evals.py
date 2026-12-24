"""Tests for Phase 10 agent evals: pass@k, trajectory grading, flaky tools, significance."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from tiny_llm import agent_evals as ae
from tiny_llm.agent_evals import (
    AGENT_TASKS,
    FlakyConfig,
    FlakySandbox,
    FlakyToolInjector,
    FlakyToolRegistry,
    ToolAwareStubGenerator,
    TraceStep,
    aggregate_grades,
    aggregate_pass_metrics,
    build_parser,
    grade_trajectory,
    main,
    mcnemar_test,
    paired_bootstrap_ci,
    pass_at_k,
    pass_metrics,
    pass_power_k,
    run_agent_evals,
    trace_from_agent_attempts,
    trace_from_agent_response,
    trace_from_coding_result,
    trace_from_multi_agent_result,
)
from tiny_llm.coding_agent import CodingAgent, CodingTask, create_toy_repo


# --- pass@k / pass^k -------------------------------------------------------


def test_pass_at_k_and_pass_power_k_known_values():
    assert pass_at_k(5, 2, 1) == pytest.approx(0.4)
    assert pass_at_k(5, 2, 2) == pytest.approx(0.7)
    assert pass_at_k(5, 2, 3) == pytest.approx(0.9)
    assert pass_at_k(5, 2, 4) == 1.0
    assert pass_at_k(5, 2, 5) == 1.0
    assert pass_power_k(5, 2, 1) == pytest.approx(0.4)
    assert pass_power_k(5, 2, 2) == pytest.approx(0.1)
    assert pass_power_k(5, 2, 3) == 0.0
    assert pass_at_k(4, 0, 1) == 0.0
    assert pass_power_k(4, 0, 1) == 0.0
    assert pass_at_k(4, 4, 4) == 1.0
    assert pass_power_k(4, 4, 4) == 1.0


@pytest.mark.parametrize(
    "args",
    [(0, 0, 1), (5, 6, 1), (5, -1, 1), (5, 2, 0), (5, 2, 6)],
)
def test_pass_estimators_validate(args):
    with pytest.raises(ValueError):
        pass_at_k(*args)
    with pytest.raises(ValueError):
        pass_power_k(*args)


def test_pass_metrics_and_aggregate():
    metrics = pass_metrics([True, False, True, True], k_values=[1, 2])
    assert metrics["n"] == 4
    assert metrics["c"] == 3
    assert metrics["pass_rate"] == pytest.approx(0.75)
    assert metrics["pass_at_k"]["1"] == pytest.approx(0.75)
    assert metrics["pass_at_k"]["2"] == pytest.approx(1.0)
    assert metrics["pass_power_k"]["2"] == pytest.approx(0.5)

    agg = aggregate_pass_metrics(
        {"a": [True, False], "b": [True, True]}, k_values=[1, 2]
    )
    assert agg["k_values"] == [1, 2]
    assert agg["mean_pass_at_k"]["1"] == pytest.approx(0.75)
    assert agg["mean_pass_power_k"]["2"] == pytest.approx(0.5)
    assert agg["tasks"]["a"]["c"] == 1
    assert agg["tasks"]["b"]["c"] == 2

    with pytest.raises(ValueError):
        pass_metrics([])
    with pytest.raises(ValueError):
        aggregate_pass_metrics({})


# --- trajectory grading ----------------------------------------------------


def test_grade_trajectory_metrics_and_recovery():
    steps = [
        TraceStep(
            kind="tool",
            name="search_corpus",
            args={"query": "dog", "k": 3},
            ok=True,
        ),
        TraceStep(
            kind="tool",
            name="calculator",
            args={"expression": "12 * 7"},
            ok=False,
            error="injected failure: transient (calculator)",
            injected_failure=True,
        ),
        TraceStep(
            kind="tool",
            name="calculator",
            args={"expression": "12 * 7"},
            ok=True,
        ),
        TraceStep(
            kind="edit",
            name="mathops.py",
            args={"file": "mathops.py", "function": "add", "expr": "a + b"},
            ok=True,
        ),
    ]
    expected = [
        {"kind": "tool", "name": "search_corpus", "args": {"query": "dog"}},
        {
            "kind": "tool",
            "name": "calculator",
            "args": {"expression": "12 * 7"},
        },
        {"kind": "edit", "name": "mathops.py", "args": {"expr": "a + b"}},
    ]
    grade = grade_trajectory(
        steps,
        expected_steps=expected,
        final_answer="The answer is 84.",
        expected_answer_contains=["84"],
        optimal_steps=3,
    )
    assert grade.steps == 4
    assert grade.optimal_steps == 3
    assert grade.extra_steps == 1
    assert grade.step_efficiency == pytest.approx(0.75)
    assert grade.tool_calls == 3
    assert grade.tool_call_success_rate == pytest.approx(2 / 3)
    assert grade.argument_accuracy == pytest.approx(1.0)
    assert grade.argument_matches == 3
    assert grade.argument_expected == 3
    assert grade.injected_failures == 1
    assert grade.recovered_failures == 1
    assert grade.recovery_rate == pytest.approx(1.0)
    assert grade.final_answer_correct is True
    assert grade.passed is True
    data = grade.to_dict()
    assert data["details"]["failures"][0]["retried_ok"] is True
    assert data["details"]["failures"][0]["recovered"] is True


def test_grade_trajectory_failure_and_argument_mismatch():
    steps = [
        TraceStep(
            kind="tool",
            name="calculator",
            args={"expression": "1 + 1"},
            ok=False,
            error="injected failure: x",
            injected_failure=True,
        )
    ]
    grade = grade_trajectory(
        steps,
        expected_steps=[
            {
                "kind": "tool",
                "name": "calculator",
                "args": {"expression": "2 + 2"},
            }
        ],
        final_answer="wrong",
        expected_answer_contains=["4"],
        optimal_steps=1,
    )
    assert grade.argument_accuracy == 0.0
    assert grade.injected_failures == 1
    assert grade.recovered_failures == 0
    assert grade.recovery_rate == 0.0
    assert grade.final_answer_correct is False
    assert grade.passed is False


def test_grade_trajectory_override_and_empty():
    grade = grade_trajectory(
        [], final_answer="", final_answer_correct=True, optimal_steps=0
    )
    assert grade.steps == 0
    assert grade.step_efficiency == 1.0
    assert grade.tool_call_success_rate is None
    assert grade.argument_accuracy is None
    assert grade.recovery_rate is None
    assert grade.passed is True

    grade2 = grade_trajectory(
        [TraceStep(kind="tool", name="x", ok=True)], optimal_steps=2
    )
    assert grade2.step_efficiency == 1.0
    assert grade2.extra_steps == 0
    assert grade2.passed is True


def test_aggregate_grades_ignores_none():
    g1 = grade_trajectory(
        [TraceStep(kind="tool", name="a", ok=True)],
        expected_steps=[{"kind": "tool", "name": "a"}],
        final_answer_correct=True,
        optimal_steps=1,
    )
    g2 = grade_trajectory(
        [
            TraceStep(
                kind="tool",
                name="a",
                ok=False,
                error="injected failure: x",
                injected_failure=True,
            )
        ],
        expected_steps=[{"kind": "tool", "name": "a"}],
        final_answer_correct=False,
        optimal_steps=1,
    )
    agg = aggregate_grades([g1, g2])
    assert agg["n"] == 2
    assert agg["passed"] == 1
    assert agg["pass_rate"] == 0.5
    assert agg["final_answer_accuracy"] == 0.5
    assert agg["mean_tool_call_success_rate"] == 0.5
    assert agg["mean_argument_accuracy"] == 1.0
    assert agg["total_injected_failures"] == 1
    assert agg["total_recovered_failures"] == 0
    assert agg["overall_recovery_rate"] == 0.0


# --- trace adapters --------------------------------------------------------


def test_trace_from_coding_result_marks_injected_tests():
    result = {
        "success": True,
        "trace": [
            {"iteration": 0, "phase": "plan", "detail": "indexed", "ok": True},
            {"iteration": 0, "phase": "test", "detail": "baseline", "ok": False},
            {"iteration": 1, "phase": "fix", "detail": "fix", "ok": True},
            {"iteration": 1, "phase": "edit", "detail": "patched", "ok": True},
            {
                "iteration": 1,
                "phase": "test",
                "detail": "pytest ok=True",
                "ok": True,
            },
            {"iteration": 1, "phase": "finish", "detail": "done", "ok": True},
        ],
        "edits": [
            {"file": "mathops.py", "function": "add", "expr": "a + b"}
        ],
    }
    steps = trace_from_coding_result(result, injected_call_numbers=[1])
    assert [step.kind for step in steps] == [
        "plan",
        "test",
        "plan",
        "edit",
        "test",
    ]
    assert steps[1].injected_failure is True
    assert steps[1].error.startswith(ae.INJECTED_FAILURE_PREFIX)
    assert steps[4].injected_failure is False
    assert steps[3].args == {
        "file": "mathops.py",
        "function": "add",
        "expr": "a + b",
    }


def test_trace_from_agent_response_and_attempts():
    response = SimpleNamespace(
        tool_calls=[
            {
                "tool": "calculator",
                "args": {"expression": "2 + 2"},
                "ok": True,
                "error": None,
            },
            {
                "tool": "get_story",
                "args": {"doc_id": "../secret"},
                "ok": False,
                "error": "unsafe argument",
            },
        ]
    )
    steps = trace_from_agent_response(response)
    assert [(s.kind, s.name, s.ok) for s in steps] == [
        ("tool", "calculator", True),
        ("tool", "get_story", False),
    ]
    assert steps[1].injected_failure is False

    attempts = [
        {
            "tool": "calculator",
            "args": {"expression": "2 + 2"},
            "ok": False,
            "error": "injected failure: x",
            "injected_failure": True,
        },
        {
            "tool": "calculator",
            "args": {"expression": "2 + 2"},
            "ok": True,
            "error": "",
            "injected_failure": False,
        },
    ]
    steps2 = trace_from_agent_attempts(attempts)
    assert steps2[0].injected_failure is True
    assert steps2[1].ok is True


def test_trace_from_multi_agent_result():
    result = SimpleNamespace(
        trace=[
            {"role": "planner", "action": "plan", "detail": "q1 | q2"},
            {"role": "researcher", "action": "research", "detail": "ok"},
            {"role": "critic", "action": "review", "detail": "verdict=accept"},
            {"role": "researcher", "action": "error", "detail": "boom"},
        ]
    )
    steps = trace_from_multi_agent_result(result)
    assert [(s.kind, s.name, s.ok) for s in steps] == [
        ("plan", "planner", True),
        ("research", "researcher", True),
        ("critic", "critic", True),
        ("error", "researcher", False),
    ]


# --- flaky tools -----------------------------------------------------------


def test_flaky_injector_modes_and_determinism():
    injector = FlakyToolInjector(FlakyConfig(fail_every_n=2))
    assert [
        injector.should_fail("calculator") for _ in range(6)
    ] == [False, True, False, True, False, True]
    assert injector.injected == 3
    injector.reset()
    assert injector.total_calls == 0
    assert injector.injected == 0

    tool_injector = FlakyToolInjector(
        FlakyConfig(fail_tools=("calculator",))
    )
    assert tool_injector.should_fail("calculator") is True
    assert tool_injector.should_fail("search_corpus") is False

    first_injector = FlakyToolInjector(
        FlakyConfig(fail_first_n_per_tool=1)
    )
    assert first_injector.should_fail("calculator") is True
    assert first_injector.should_fail("calculator") is False
    assert first_injector.should_fail("search_corpus") is True
    assert first_injector.should_fail("search_corpus") is False

    a = FlakyToolInjector(FlakyConfig(failure_rate=0.5, seed=7))
    b = FlakyToolInjector(FlakyConfig(failure_rate=0.5, seed=7))
    seq_a = [a.should_fail("calculator") for _ in range(20)]
    seq_b = [b.should_fail("calculator") for _ in range(20)]
    assert seq_a == seq_b
    assert any(seq_a)
    assert not all(seq_a)


def test_flaky_tool_registry_retry_and_attempt_log(tmp_path):
    injector = FlakyToolInjector(FlakyConfig(fail_first_n_per_tool=1))
    registry = FlakyToolRegistry(
        None,
        None,
        tmp_path,
        allowed_tools={"calculator"},
        injector=injector,
        max_retries=1,
    )
    result = registry.call("calculator", {"expression": "2 + 2"})
    assert result.ok is True
    assert result.output == "4.0"
    assert len(registry.attempt_log) == 2
    assert registry.attempt_log[0]["injected_failure"] is True
    assert registry.attempt_log[0]["ok"] is False
    assert registry.attempt_log[1]["ok"] is True
    assert registry.attempt_log[1]["attempt"] == 2

    no_retry = FlakyToolRegistry(
        None,
        None,
        tmp_path,
        allowed_tools={"calculator"},
        injector=FlakyToolInjector(FlakyConfig(fail_first_n_per_tool=1)),
        max_retries=0,
    )
    failed = no_retry.call("calculator", {"expression": "2 + 2"})
    assert failed.ok is False
    assert failed.error.startswith(ae.INJECTED_FAILURE_PREFIX)
    assert len(no_retry.attempt_log) == 1

    always = FlakyToolRegistry(
        None,
        None,
        tmp_path,
        allowed_tools={"calculator"},
        injector=FlakyToolInjector(
            FlakyConfig(fail_tools=("calculator",))
        ),
        max_retries=2,
    )
    failed_always = always.call("calculator", {"expression": "2 + 2"})
    assert failed_always.ok is False
    assert len(always.attempt_log) == 3


def test_flaky_sandbox_injects_without_subprocess(tmp_path):
    injector = FlakyToolInjector(FlakyConfig(fail_every_n=1))
    sandbox = FlakySandbox(workdir=tmp_path, injector=injector)
    result = sandbox.run_pytest(["-q"])
    assert result.ok is False
    assert result.returncode == 1
    assert result.stderr.startswith(ae.INJECTED_FAILURE_PREFIX)
    assert sandbox.pytest_calls == 1
    assert sandbox.injected_pytest_calls == [1]


def test_flaky_sandbox_recovers_in_coding_agent(tmp_path):
    repo = create_toy_repo(tmp_path / "repo", variant="add")
    injector = FlakyToolInjector(FlakyConfig(fail_first_n_per_tool=1))
    sandbox = FlakySandbox(workdir=repo, injector=injector)
    agent = CodingAgent(sandbox, max_iterations=2)
    result = agent.solve(
        CodingTask(
            name="fix_add",
            description="Fix add(a, b) so pytest passes.",
            test_args=["-q"],
            max_iterations=2,
        )
    )
    assert result["success"] is True
    assert sandbox.pytest_calls == 2
    assert sandbox.injected_pytest_calls == [1]
    steps = trace_from_coding_result(
        result, injected_call_numbers=sandbox.injected_pytest_calls
    )
    grade = grade_trajectory(
        steps,
        expected_steps=[
            {
                "kind": "edit",
                "name": "mathops.py",
                "args": {"function": "add", "expr": "a + b"},
            }
        ],
        final_answer_correct=result["success"],
        optimal_steps=5,
        tool_kinds=("test",),
    )
    assert grade.injected_failures == 1
    assert grade.recovered_failures == 1
    assert grade.recovery_rate == 1.0
    assert grade.passed is True


# --- significance tests ----------------------------------------------------


def test_mcnemar_exact_and_continuity_corrected():
    a = [1] * 8 + [0] * 2
    b = [0] * 10
    result = mcnemar_test(a, b)
    assert result["a_only"] == 8
    assert result["b_only"] == 0
    assert result["discordant"] == 8
    assert result["exact_p_value"] == pytest.approx(2 / 256)
    assert result["continuity_corrected_chi2"] == pytest.approx(49 / 8)
    expected_chi2_p = math.erfc(math.sqrt((49 / 8) / 2))
    assert result["continuity_corrected_p_value"] == pytest.approx(
        expected_chi2_p
    )
    assert result["p_value"] == pytest.approx(result["exact_p_value"])
    assert result["significant"] is True

    symmetric = mcnemar_test([1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1])
    assert symmetric["a_only"] == 3
    assert symmetric["b_only"] == 3
    assert symmetric["exact_p_value"] == pytest.approx(1.0)
    assert symmetric["continuity_corrected_chi2"] == 0.0
    assert symmetric["continuity_corrected_p_value"] == pytest.approx(1.0)

    mixed = mcnemar_test([1] * 5 + [0], [0] * 5 + [1])
    assert mixed["a_only"] == 5
    assert mixed["b_only"] == 1
    assert mixed["exact_p_value"] == pytest.approx(14 / 64)
    assert mixed["continuity_corrected_chi2"] == pytest.approx(9 / 6)

    same = mcnemar_test([1, 0, 1], [1, 0, 1])
    assert same["discordant"] == 0
    assert same["exact_p_value"] == 1.0
    assert same["continuity_corrected_chi2"] == 0.0
    assert same["continuity_corrected_p_value"] == 1.0


def test_mcnemar_and_bootstrap_validation():
    with pytest.raises(ValueError):
        mcnemar_test([1, 0], [1])
    with pytest.raises(ValueError):
        mcnemar_test([2], [1])
    with pytest.raises(ValueError):
        mcnemar_test([1], [1], alpha=1.0)
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1, 0], [1])
    with pytest.raises(ValueError):
        paired_bootstrap_ci([], [])
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1], [0], n_resamples=0)
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1], [0], confidence=1.0)


def test_paired_bootstrap_ci_deterministic_and_bounds():
    a = [1] * 8 + [0] * 2
    b = [0] * 10
    first = paired_bootstrap_ci(a, b, n_resamples=500, seed=123)
    second = paired_bootstrap_ci(a, b, n_resamples=500, seed=123)
    assert first == second
    assert first["estimate"] == pytest.approx(0.8)
    assert first["mean_a"] == pytest.approx(0.8)
    assert first["mean_b"] == pytest.approx(0.0)
    assert first["low"] <= first["estimate"] <= first["high"]
    assert -1.0 <= first["low"] <= first["high"] <= 1.0

    identical = paired_bootstrap_ci(
        [1, 0, 1], [1, 0, 1], n_resamples=100, seed=1
    )
    assert identical["estimate"] == 0.0
    assert identical["low"] == 0.0
    assert identical["high"] == 0.0

    all_diff = paired_bootstrap_ci(
        [1, 1, 1], [0, 0, 0], n_resamples=100, seed=1
    )
    assert all_diff["estimate"] == 1.0
    assert all_diff["low"] == 1.0
    assert all_diff["high"] == 1.0


# --- generator and CLI -----------------------------------------------------


def test_tool_aware_stub_generator():
    generator = ToolAwareStubGenerator()
    prompt = (
        "System: x\nDocuments:\n"
        '<document id="story_001">\nOnce upon a time\n</document>\n'
        "Tool results:\ncalculator: 84.0\n"
        "list_stories: story_001: hi\nQuestion: q\nAnswer:"
    )
    # Documents are present without a search_corpus line in Tool results,
    # matching GuardedAgent's prompt format.
    result = generator.generate(prompt)
    assert "84.0" in result.text
    assert "story_001" in result.text
    assert "Once upon a time" in result.text
    empty = generator.generate(
        "System: x\nDocuments:\n(none)\nTool results:\n(none)\n"
        "Question: q\nAnswer:"
    )
    assert "could not find" in empty.text


def test_build_parser_defaults():
    args = build_parser().parse_args([])
    assert args.results == ae.DEFAULT_RESULTS
    assert args.seed == 1337
    assert args.coding_trials == 4
    assert args.agent_trials == 6
    assert args.bootstrap_resamples == 2000


def test_cli_main_writes_results(tmp_path, monkeypatch):
    captured = {}

    def fake_run_agent_evals(**kwargs):
        captured.update(kwargs)
        payload = {
            "verdict": "fake verdict",
            "summary": {
                "coding_pass_at_1": 0.5,
                "coding_pass_at_2": 1.0,
                "coding_pass_power_2": 0.0,
                "coding_mean_step_efficiency": 1.0,
                "coding_argument_accuracy": 1.0,
                "coding_recovery_rate": 0.5,
                "agent_retry_pass_at_1": 0.8,
                "agent_no_retry_pass_at_1": 0.4,
                "retry_vs_no_retry_exact_p": 0.01,
                "retry_vs_no_retry_bootstrap_low": 0.1,
                "retry_vs_no_retry_bootstrap_high": 0.5,
                "guarded_pass_rate": 1.0,
                "unguarded_pass_rate": 0.5,
                "guarded_vs_unguarded_exact_p": 0.02,
                "guarded_vs_unguarded_bootstrap_low": 0.2,
                "guarded_vs_unguarded_bootstrap_high": 0.6,
                "multi_agent_step_efficiency": 1.0,
                "multi_agent_argument_accuracy": 1.0,
                "multi_agent_final_answer_correct": True,
                "multi_agent_tool_call_success_rate": 1.0,
            },
        }
        path = Path(kwargs["results_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
        return payload

    monkeypatch.setattr(ae, "run_agent_evals", fake_run_agent_evals)
    out = tmp_path / "out.json"
    code = main(
        [
            "--results",
            str(out),
            "--seed",
            "7",
            "--coding-trials",
            "2",
            "--agent-trials",
            "3",
            "--bootstrap-resamples",
            "50",
        ]
    )
    assert code == 0
    assert out.exists()
    assert captured["seed"] == 7
    assert captured["coding_trials"] == 2
    assert captured["agent_trials"] == 3
    assert captured["bootstrap_resamples"] == 50
    assert captured["results_path"] == str(out)


# --- real pipeline ---------------------------------------------------------


def test_run_agent_evals_real_pipeline(tmp_path):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "story_001.txt").write_text(
        "Once upon a time there was a little dog named Max. The dog loved "
        "to play in the park with the children. Every day the dog ran "
        "through the grass and chased the ball.",
        encoding="utf-8",
    )
    (corpus_dir / "story_002.txt").write_text(
        "Once upon a time there was a rabbit named Ben. The rabbit liked "
        "to hop in the meadow. "
        + "The rabbit nibbled the clover and watched the clouds drift by. "
        * 40,
        encoding="utf-8",
    )
    (corpus_dir / "story_003.txt").write_text(
        "Once upon a time there was a cat named Lily. The cat liked to "
        "sleep by the warm fire and watch the birds outside.",
        encoding="utf-8",
    )
    results_path = tmp_path / "phase10_agent_evals_results.json"
    results = run_agent_evals(
        results_path=results_path, corpus_dir=corpus_dir
    )
    assert results_path.exists()
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["verdict"] == results["verdict"]
    assert isinstance(payload["verdict"], str)
    assert "\n" not in payload["verdict"]
    assert set(payload) >= {
        "verdict",
        "summary",
        "config",
        "pass_at_k",
        "trajectory_grading",
        "flaky_tools",
        "significance",
        "caveats",
    }
    summary = payload["summary"]
    assert summary["coding_trials"] == 4
    assert summary["coding_pass_at_1"] == pytest.approx(0.75)
    assert summary["coding_pass_at_2"] == pytest.approx(1.0)
    assert summary["coding_pass_power_2"] == pytest.approx(0.5)
    assert summary["coding_argument_accuracy"] == pytest.approx(1.0)
    assert summary["coding_recovery_rate"] == pytest.approx(0.5)
    assert summary["coding_final_answer_accuracy"] == pytest.approx(0.75)
    assert summary["agent_tasks"] == len(AGENT_TASKS) == 5
    assert summary["agent_trials_per_task"] == 6
    assert summary["agent_retry_pass_at_1"] == pytest.approx(25 / 30)
    assert summary["agent_no_retry_pass_at_1"] == pytest.approx(14 / 30)
    assert summary["agent_retry_pass_power_2"] == pytest.approx(2 / 3)
    assert summary["agent_no_retry_pass_power_2"] == pytest.approx(
        (4 * 0.2 + 1 / 15) / 5
    )
    assert summary["agent_retry_argument_accuracy"] == pytest.approx(1.0)
    assert summary["agent_no_retry_argument_accuracy"] == pytest.approx(1.0)
    assert summary["agent_no_retry_recovery_rate"] == 0.0
    assert 0.0 < summary["agent_retry_recovery_rate"] < 1.0
    assert summary["multi_agent_step_efficiency"] == pytest.approx(1.0)
    assert summary["multi_agent_argument_accuracy"] == pytest.approx(1.0)
    assert summary["multi_agent_final_answer_correct"] is True
    assert summary["multi_agent_tool_call_success_rate"] == pytest.approx(1.0)
    assert summary["guarded_pass_rate"] == pytest.approx(1.0)
    assert summary["unguarded_pass_rate"] == pytest.approx(9 / 18)
    assert summary["guarded_vs_unguarded_exact_p"] == pytest.approx(2 / 512)
    assert summary["retry_vs_no_retry_exact_p"] == pytest.approx(2 / 2048)
    assert (
        summary["retry_vs_no_retry_bootstrap_low"]
        <= summary["retry_vs_no_retry_bootstrap_high"]
    )
    assert (
        summary["guarded_vs_unguarded_bootstrap_low"]
        <= summary["guarded_vs_unguarded_bootstrap_high"]
    )
    assert (
        payload["pass_at_k"]["coding_agent"]["mean_pass_at_k"]["1"]
        == pytest.approx(0.75)
    )
    assert (
        payload["significance"]["guarded_vs_unguarded"]["mcnemar"]["a_only"]
        == 9
    )
    assert (
        payload["significance"]["retry_vs_no_retry"]["mcnemar"]["a_only"]
        == 11
    )
    assert (
        payload["trajectory_grading"]["multi_agent"]["grade"][
            "final_answer_correct"
        ]
        is True
    )
    assert (
        payload["flaky_tools"]["agent_retry_vs_no_retry"]["retry"][
            "total_injected_failures"
        ]
        > 0
    )
