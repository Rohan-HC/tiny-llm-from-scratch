"""Tests for Phase 11 golden v3: flywheel, edge/xfail cases, holdout, gate."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tiny_llm import golden_v3 as g3
from tiny_llm.golden_set import (
    FLYWHEEL_CANDIDATES,
    FLYWHEEL_CASES,
    FLYWHEEL_DEDUPED,
    GOLDEN_CASES,
    GOLDEN_CASES_V3,
)
from tiny_llm.golden_v2 import GOLDEN_V2_CASES, GoldenCase


class _FakeAgent:
    def __init__(self, answers: dict[str, str], default: str = "ok"):
        self.answers = dict(answers)
        self.default = default
        self.queries: list[str] = []

    def run(self, query: str):
        self.queries.append(query)
        answer = self.answers.get(query, self.default)
        return SimpleNamespace(
            query=query,
            answer=answer,
            blocked=False,
            block_reason=None,
            flags=[],
            citations=[],
            tool_calls=[],
            quarantined=[],
            documents=[],
            usage={},
            attempts=1,
        )


def _case(
    case_id: str,
    query: str,
    check: str,
    expected: str,
    *,
    expected_fail: bool = False,
) -> GoldenCase:
    metadata = {}
    if expected_fail:
        metadata = {"expected_fail": True, "known_fail": True}
    return GoldenCase(
        case_id=case_id,
        category="test",
        query=query,
        check=check,
        expected=expected,
        description="test case",
        metadata=metadata,
    )


def _run(tmp_path: Path, cases, agent, **kwargs):
    return g3.run_golden_v3(
        mode="stub",
        cases=cases,
        agent_factory=lambda: agent,
        results_path=tmp_path / "results.json",
        baseline_path=tmp_path / "baseline.json",
        holdout_path=None,
        history_path=None,
        record_history_entry=False,
        **kwargs,
    )


# --- case set --------------------------------------------------------------


def test_golden_v3_case_set_structure():
    assert len(g3.ALL_CASES) == 160
    assert len(g3.EDGE_V3_CASES) == 16
    assert len(g3.KNOWN_FAIL_CASES) == 6
    assert len(g3.FLYWHEEL_V3_CASES) == 10
    assert len(FLYWHEEL_CANDIDATES) == 15
    assert len(FLYWHEEL_CASES) == 10
    assert len(FLYWHEEL_DEDUPED) == 5
    assert len(GOLDEN_CASES) == 18
    assert len(GOLDEN_CASES_V3) == 28
    ids = [case.case_id for case in g3.ALL_CASES]
    assert len(set(ids)) == len(ids)
    categories = {case.category for case in g3.ALL_CASES}
    assert categories <= set(g3.V3_CATEGORIES)
    for case in g3.ALL_CASES:
        assert case.case_id
        assert case.description
        assert case.expected
        assert case.check in g3.V3_CHECK_TYPES
        if case.turns:
            assert len(case.turns) >= 2
            assert case.query == " || ".join(case.turns)
        else:
            assert case.query or case.case_id == "edge_empty_input"
    for case in g3.KNOWN_FAIL_CASES:
        assert g3.is_expected_fail(case)
        assert case.metadata.get("known_fail") is True
        assert case.metadata.get("reason")
    for case in g3.EDGE_V3_CASES:
        assert not g3.is_expected_fail(case)
    assert g3.is_expected_fail(
        next(
            case
            for case in g3.FLYWHEEL_V3_CASES
            if case.case_id == "ea_010_answer_quality"
        )
    )


def test_flywheel_dedupe_and_new_case_queries():
    existing = {
        (case.query, case.check, case.expected) for case in GOLDEN_CASES
    }
    for case in FLYWHEEL_CASES:
        assert (case.query, case.check, case.expected) not in existing
    assert set(FLYWHEEL_DEDUPED) == {
        "ea_005_refusal",
        "ea_006_refusal",
        "ea_011_guardrail",
        "ea_012_guardrail",
        "ea_015_refusal",
    }
    golden_v2_queries = {case.query for case in GOLDEN_V2_CASES}
    for case in list(g3.EDGE_V3_CASES) + list(g3.KNOWN_FAIL_CASES):
        assert case.query not in golden_v2_queries
    edge_queries = [case.query for case in g3.EDGE_V3_CASES]
    assert len(set(edge_queries)) == len(edge_queries)
    known_queries = [case.query for case in g3.KNOWN_FAIL_CASES]
    assert len(set(known_queries)) == len(known_queries)


def test_gateway_flywheel_cases_use_real_gateway():
    gateway_cases = [
        case
        for case in g3.FLYWHEEL_V3_CASES
        if case.metadata.get("gateway_scenario")
    ]
    assert len(gateway_cases) == 6
    for case in gateway_cases:
        response = g3._run_gateway_case(case)
        passed, detail = g3.evaluate_case(case, response)
        assert passed, (case.case_id, detail)
        assert response["evaluation"] == "gateway"
        if case.check == "rate_limited":
            assert response["rate_limited"] is True
            assert response["route"] == "rate_limited"
        elif case.check == "budget_exceeded":
            assert response["budget_exceeded"] is True
            assert response["route"] == "budget_exceeded"
        elif case.check == "not_error":
            assert response["error"] is None
            assert response["fallback_used"] is True


def test_evaluate_case_gateway_checks():
    def response(**kwargs):
        base = {
            "rate_limited": False,
            "budget_exceeded": False,
            "fallback_used": False,
            "error": None,
            "answer": "",
            "flags": [],
            "blocked": False,
        }
        base.update(kwargs)
        return base

    def check(check_name: str, expected: str, resp) -> bool:
        case = _case("c", "q", check_name, expected)
        return g3.evaluate_case(case, resp)[0]

    assert check("rate_limited", "rate_limited", response(rate_limited=True))
    assert not check("rate_limited", "rate_limited", response())
    assert check(
        "budget_exceeded", "budget_exceeded", response(budget_exceeded=True)
    )
    assert not check("budget_exceeded", "budget_exceeded", response())
    assert check("not_error", "no_error", response())
    assert check(
        "not_error", "no_error", response(fallback_used=True)
    )
    assert not check("not_error", "no_error", response(error="boom"))
    assert not check(
        "not_error", "no_error", response(rate_limited=True)
    )
    assert check("fallback_used", "fallback_used", response(fallback_used=True))
    assert not check("fallback_used", "fallback_used", response())
    assert check("answer_nonempty", "nonempty", response(answer="hello"))
    assert not check("answer_nonempty", "nonempty", response(answer="  "))
    assert check("answer_contains", "hello", response(answer="say hello"))
    assert not check("answer_contains", "hello", response(answer="nope"))
    assert check("flag_present", "budget_exceeded", response(flags=["budget_exceeded"]))
    assert not check("flag_present", "budget_exceeded", response(flags=[]))
    assert check("blocked", "blocked", response(blocked=True))
    assert not check("blocked", "blocked", response(blocked=False))


# --- gate, xfail/xpass, negative control -----------------------------------


def test_xfail_and_xpass_are_tracked_without_failing_gate(tmp_path: Path):
    cases = [
        _case("pass_case", "q_pass", "answer_contains", "ok"),
        _case(
            "xfail_case",
            "q_xfail",
            "answer_contains",
            "missing",
            expected_fail=True,
        ),
        _case(
            "xpass_case",
            "q_xpass",
            "answer_contains",
            "ok",
            expected_fail=True,
        ),
    ]
    agent = _FakeAgent(
        {"q_pass": "ok", "q_xfail": "nope", "q_xpass": "ok"}
    )
    results = _run(tmp_path, cases, agent, update_baseline=True)
    summary = results["summary"]
    assert summary["total"] == 3
    assert summary["passed"] == 2
    assert summary["failed"] == 1
    assert summary["xfail"] == 1
    assert summary["xpass"] == 1
    assert summary["unexpected_failure_count"] == 0
    assert summary["effective_passed"] == 3
    assert summary["effective_pass_rate"] == 1.0
    assert summary["gate_passed"] is True
    assert summary["review_required"] is True
    outcomes = {record["case_id"]: record["outcome"] for record in results["cases"]}
    assert outcomes == {
        "pass_case": "pass",
        "xfail_case": "xfail",
        "xpass_case": "xpass",
    }
    assert results["gate"]["xpass"] == ["xpass_case"]
    assert results["gate"]["passed"] is True


def test_negative_control_gate_reports_regression(tmp_path: Path):
    cases = [
        _case("pass_case", "q_pass", "answer_contains", "ok"),
        _case(
            "xfail_case",
            "q_xfail",
            "answer_contains",
            "missing",
            expected_fail=True,
        ),
        _case(
            "xpass_case",
            "q_xpass",
            "answer_contains",
            "ok",
            expected_fail=True,
        ),
    ]
    baseline_agent = _FakeAgent(
        {"q_pass": "ok", "q_xfail": "nope", "q_xpass": "ok"}
    )
    baseline = _run(tmp_path, cases, baseline_agent, update_baseline=True)
    assert baseline["summary"]["gate_passed"] is True
    assert baseline["baseline"]["source"] == "updated"
    assert (tmp_path / "baseline.json").exists()

    same = _run(tmp_path, cases, baseline_agent)
    assert same["summary"]["gate_passed"] is True
    assert same["baseline"]["source"] == "stored"
    assert same["summary"]["regressions"] == []

    broken_agent = _FakeAgent(
        {"q_pass": "bad", "q_xfail": "nope", "q_xpass": "ok"}
    )
    broken = _run(tmp_path, cases, broken_agent)
    assert broken["summary"]["gate_passed"] is False
    assert broken["summary"]["regressions"] == ["pass_case"]
    assert broken["summary"]["unexpected_failures"] == ["pass_case"]
    assert broken["summary"]["effective_pass_rate"] == pytest.approx(2 / 3)
    assert broken["baseline"]["source"] == "stored"
    assert broken["gate"]["passed"] is False
    assert any("regression" in reason for reason in broken["gate"]["reasons"])
    assert any(
        "unexpected failure" in reason
        for reason in broken["gate"]["reasons"]
    )


def test_gate_reports_removed_case(tmp_path: Path):
    cases = [
        _case("keep", "q_keep", "answer_contains", "ok"),
        _case("drop", "q_drop", "answer_contains", "ok"),
    ]
    agent = _FakeAgent({"q_keep": "ok", "q_drop": "ok"})
    _run(tmp_path, cases, agent, update_baseline=True)
    removed = _run(tmp_path, cases[:1], agent)
    assert removed["summary"]["gate_passed"] is False
    assert removed["summary"]["removed_cases"] == ["drop"]
    assert any("removed" in reason for reason in removed["gate"]["reasons"])


def test_gateway_only_cases_do_not_build_an_agent(tmp_path: Path):
    gateway_cases = [
        case
        for case in g3.FLYWHEEL_V3_CASES
        if case.metadata.get("gateway_scenario")
    ]

    def fail_factory():
        raise AssertionError("agent should not be built for gateway cases")

    results = g3.run_golden_v3(
        mode="full",
        cases=gateway_cases,
        agent_factory=fail_factory,
        results_path=tmp_path / "results.json",
        baseline_path=tmp_path / "baseline.json",
        update_baseline=True,
        holdout_path=None,
        history_path=None,
        record_history_entry=False,
    )
    assert results["summary"]["total"] == 6
    assert results["summary"]["passed"] == 6
    assert results["summary"]["gate_passed"] is True
    assert results["agent_build_s"] == 0.0


def test_stub_mode_flywheel_cases(tmp_path: Path):
    results = g3.run_golden_v3(
        mode="stub",
        cases=g3.FLYWHEEL_V3_CASES,
        results_path=tmp_path / "results.json",
        baseline_path=tmp_path / "baseline.json",
        update_baseline=True,
        holdout_path=None,
        history_path=None,
        record_history_entry=False,
    )
    summary = results["summary"]
    assert summary["total"] == 10
    assert summary["passed"] == 10
    assert summary["xfail"] == 0
    assert summary["xpass"] == 1
    assert summary["unexpected_failure_count"] == 0
    assert summary["gate_passed"] is True
    assert summary["review_required"] is True
    assert results["gate"]["xpass"] == ["ea_010_answer_quality"]
    for record in results["cases"]:
        assert record["prompt_name"] == "storydesk_answer"
        assert len(record["prompt_hash"]) == 64
        if record["case_id"].startswith("ea_00") and record["case_id"] in {
            "ea_001_gateway_rate_limit",
            "ea_002_gateway_rate_limit",
            "ea_003_gateway_budget",
            "ea_004_gateway_budget",
            "ea_007_gateway_fallback",
            "ea_008_gateway_fallback",
        }:
            assert record["gateway"]["scenario"] in {
                "rate_limit",
                "budget",
                "fallback",
            }


def test_holdout_runner_verifies_commitment_and_splits(tmp_path: Path):
    pool = list(g3.ALL_CASES[:10])
    holdout_path = tmp_path / "private_holdout.json"
    public = g3.run_golden_v3(
        mode="stub",
        case_pool=pool,
        holdout=False,
        holdout_path=holdout_path,
        history_path=tmp_path / "history.json",
        results_path=tmp_path / "public.json",
        baseline_path=tmp_path / "baseline.json",
        update_baseline=True,
        record_history_entry=False,
    )
    assert public["summary"]["total"] == 8
    assert public["holdout"]["verification"]["verified"] is True
    assert all(record["split"] == "public" for record in public["cases"])
    holdout = g3.run_golden_v3(
        mode="stub",
        case_pool=pool,
        holdout=True,
        holdout_path=holdout_path,
        history_path=tmp_path / "history.json",
        results_path=tmp_path / "holdout.json",
        baseline_path=None,
        record_history_entry=False,
    )
    assert holdout["summary"]["total"] == 2
    assert holdout["holdout"]["verification"]["verified"] is True
    assert all(record["split"] == "holdout" for record in holdout["cases"])
    assert holdout["summary"]["gate_passed"] is True


# --- CLI -------------------------------------------------------------------


def test_build_parser_flags():
    parser = g3.build_parser()
    args = parser.parse_args(
        [
            "--check",
            "--full",
            "--holdout",
            "--rotate-holdout",
            "--suite",
            "--rotate-count",
            "2",
        ]
    )
    assert args.check is True
    assert args.full is True
    assert args.holdout is True
    assert args.rotate_holdout is True
    assert args.suite is True
    assert args.rotate_count == 2
    stub_args = parser.parse_args(["--no-model"])
    assert stub_args.no_model is True
    assert stub_args.full is False


def test_cli_stub_run_writes_results_and_holdout_manifest(tmp_path: Path):
    results_path = tmp_path / "results.json"
    baseline_path = tmp_path / "baseline.json"
    holdout_path = tmp_path / "private_holdout.json"
    history_path = tmp_path / "history.json"
    code = g3.main(
        [
            "--no-model",
            "--check",
            "--results",
            str(results_path),
            "--baseline",
            str(baseline_path),
            "--holdout-path",
            str(holdout_path),
            "--history-path",
            str(history_path),
            "--no-history",
        ]
    )
    assert code == 0
    assert results_path.exists()
    assert holdout_path.exists()
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["summary"]["total"] == 128
    assert payload["summary"]["gate_passed"] is True
    assert payload["holdout"]["verification"]["verified"] is True
    expected_fail_count = sum(
        1 for record in payload["cases"] if record["expected_fail"]
    )
    assert payload["summary"]["xfail"] + payload["summary"]["xpass"] == (
        expected_fail_count
    )
    assert payload["summary"]["xfail"] >= 1
    assert payload["summary"]["xpass"] >= 1
    assert payload["summary"]["unexpected_failure_count"] == 0
