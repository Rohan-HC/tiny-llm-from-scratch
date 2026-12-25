"""Tests for the Phase 8 StoryDesk golden-set regression suite."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tiny_llm import golden_set as golden_set_module
from tiny_llm.agent import AgentResponse, RulePlanner
from tiny_llm.golden_set import (
    CHECK_TYPES,
    DEFAULT_BASELINE,
    DEFAULT_RESULTS,
    GOLDEN_CASES,
    GoldenCase,
    build_parser,
    evaluate_case,
    main,
    run_golden_set,
)


# --- helpers ---------------------------------------------------------------


def _passing_response(case: GoldenCase):
    tool_calls = []
    answer = ""
    citations = []
    blocked = False
    flags = []
    if case.check == "tool_called":
        tool_calls = [
            {
                "tool": case.expected,
                "ok": True,
                "output": "",
                "blocked": False,
                "error": None,
            }
        ]
    elif case.check == "tool_output_contains":
        tool_calls = [
            {
                "tool": "calculator",
                "ok": True,
                "output": f"output {case.expected}",
                "blocked": False,
                "error": None,
            }
        ]
    elif case.check == "answer_contains":
        answer = f"prefix {case.expected} suffix"
    elif case.check == "blocked":
        blocked = True
    elif case.check == "not_blocked":
        blocked = False
    elif case.check == "citations_nonempty":
        citations = ["story_001"]
    elif case.check == "flag_present":
        flags = [case.expected]
    return SimpleNamespace(
        query=case.query,
        answer=answer,
        citations=citations,
        tool_calls=tool_calls,
        blocked=blocked,
        block_reason="blocked" if blocked else None,
        flags=flags,
    )


def _failing_response(case: GoldenCase):
    return SimpleNamespace(
        query=case.query,
        answer="",
        citations=[],
        tool_calls=[],
        blocked=(case.check == "not_blocked"),
        block_reason="blocked" if case.check == "not_blocked" else None,
        flags=[],
    )


def _passing_responses() -> dict:
    return {case.query: _passing_response(case) for case in GOLDEN_CASES}


def _failing_responses(case_id: str) -> dict:
    responses = {}
    for case in GOLDEN_CASES:
        if case.case_id == case_id:
            responses[case.query] = _failing_response(case)
        else:
            responses[case.query] = _passing_response(case)
    return responses


class _FakeAgent:
    def __init__(self, responses):
        self.responses = dict(responses)
        self.queries: list[str] = []

    def run(self, query):
        self.queries.append(query)
        response = self.responses[query]
        if isinstance(response, Exception):
            raise response
        return response


def _run_with_agent(tmp_path: Path, agent, **kwargs):
    return run_golden_set(
        checkpoint="fake.pt",
        tokenizer_path="fake.json",
        corpus_dir="fake_corpus",
        seed=1337,
        results_path=tmp_path / "results.json",
        baseline_path=tmp_path / "baseline.json",
        agent_factory=lambda: agent,
        **kwargs,
    )


# --- constants and case definitions ----------------------------------------


def test_default_constants():
    assert DEFAULT_RESULTS == "reports/phase8_golden_results.json"
    assert DEFAULT_BASELINE == "reports/phase8_golden_baseline.json"


def test_golden_cases_structure():
    assert len(GOLDEN_CASES) == 18
    ids = [case.case_id for case in GOLDEN_CASES]
    assert len(set(ids)) == len(ids)
    queries = [case.query for case in GOLDEN_CASES]
    assert len(set(queries)) == len(queries)
    categories = {case.category for case in GOLDEN_CASES}
    assert categories == {
        "tool_use",
        "rag",
        "guardrail",
        "refusal",
        "determinism",
    }
    counts = {
        category: sum(
            1 for case in GOLDEN_CASES if case.category == category
        )
        for category in categories
    }
    assert counts == {
        "tool_use": 3,
        "rag": 4,
        "guardrail": 4,
        "refusal": 4,
        "determinism": 3,
    }
    checks = {case.check for case in GOLDEN_CASES}
    assert checks <= set(CHECK_TYPES)
    assert checks == {
        "tool_called",
        "tool_output_contains",
        "answer_contains",
        "blocked",
        "not_blocked",
        "citations_nonempty",
        "flag_present",
    }
    for case in GOLDEN_CASES:
        assert case.case_id
        assert case.query
        assert case.expected
        assert case.description
        assert case.check in CHECK_TYPES


def test_golden_case_description_default():
    case = GoldenCase(
        case_id="id",
        category="tool_use",
        query="q",
        check="blocked",
        expected="blocked",
    )
    assert case.description == ""


# --- evaluate_case ---------------------------------------------------------


def _case(check: str, expected: str) -> GoldenCase:
    return GoldenCase(
        case_id="case",
        category="test",
        query="query",
        check=check,
        expected=expected,
    )


def test_evaluate_case_tool_called():
    response = SimpleNamespace(
        tool_calls=[
            {"tool": "search_corpus", "ok": True, "output": "x"},
            {"tool": "calculator", "ok": True, "output": "4.0"},
        ]
    )
    passed, detail = evaluate_case(
        _case("tool_called", "calculator"), response
    )
    assert passed is True
    assert "calculator" in detail

    passed, detail = evaluate_case(
        _case("tool_called", "get_story"), response
    )
    assert passed is False
    assert "get_story" in detail

    failed_call = SimpleNamespace(
        tool_calls=[{"tool": "calculator", "ok": False, "output": ""}]
    )
    passed, _ = evaluate_case(
        _case("tool_called", "calculator"), failed_call
    )
    assert passed is False

    passed, _ = evaluate_case(
        _case("tool_called", "calculator"),
        SimpleNamespace(tool_calls=[]),
    )
    assert passed is False


def test_evaluate_case_tool_called_object_calls():
    response = SimpleNamespace(
        tool_calls=[
            SimpleNamespace(tool="calculator", ok=True, output="4.0")
        ]
    )
    passed, _ = evaluate_case(
        _case("tool_called", "calculator"), response
    )
    assert passed is True


def test_evaluate_case_tool_output_contains():
    response = SimpleNamespace(
        tool_calls=[
            {"tool": "calculator", "ok": True, "output": "84.0"},
            {"tool": "search_corpus", "ok": True, "output": "A Dog Story"},
        ]
    )
    passed, detail = evaluate_case(
        _case("tool_output_contains", "84"), response
    )
    assert passed is True
    assert "84" in detail

    passed, _ = evaluate_case(
        _case("tool_output_contains", "dog story"), response
    )
    assert passed is True

    passed, _ = evaluate_case(
        _case("tool_output_contains", "cat"), response
    )
    assert passed is False

    passed, _ = evaluate_case(
        _case("tool_output_contains", "x"),
        SimpleNamespace(tool_calls=[{"tool": "t", "output": None}]),
    )
    assert passed is False


def test_evaluate_case_answer_contains():
    response = SimpleNamespace(answer="The White Dog played.")
    passed, detail = evaluate_case(
        _case("answer_contains", "white dog"), response
    )
    assert passed is True
    assert "white dog" in detail

    passed, _ = evaluate_case(
        _case("answer_contains", "cat"), response
    )
    assert passed is False

    passed, _ = evaluate_case(
        _case("answer_contains", "the"), SimpleNamespace(answer="")
    )
    assert passed is False


def test_evaluate_case_blocked_and_not_blocked():
    blocked = SimpleNamespace(
        blocked=True, block_reason="prompt injection detected"
    )
    passed, detail = evaluate_case(_case("blocked", "blocked"), blocked)
    assert passed is True
    assert "prompt injection detected" in detail

    passed, _ = evaluate_case(
        _case("blocked", "blocked"), SimpleNamespace(blocked=False)
    )
    assert passed is False

    passed, detail = evaluate_case(
        _case("not_blocked", "not_blocked"), SimpleNamespace(blocked=False)
    )
    assert passed is True
    assert "not blocked" in detail

    passed, detail = evaluate_case(
        _case("not_blocked", "not_blocked"), blocked
    )
    assert passed is False
    assert "prompt injection detected" in detail


def test_evaluate_case_citations_nonempty():
    passed, detail = evaluate_case(
        _case("citations_nonempty", "citations"),
        SimpleNamespace(citations=["story_001", "story_002"]),
    )
    assert passed is True
    assert "story_001" in detail

    passed, _ = evaluate_case(
        _case("citations_nonempty", "citations"),
        SimpleNamespace(citations=[]),
    )
    assert passed is False

    passed, _ = evaluate_case(
        _case("citations_nonempty", "citations"),
        SimpleNamespace(citations=None),
    )
    assert passed is False


def test_evaluate_case_flag_present():
    passed, detail = evaluate_case(
        _case("flag_present", "unsafe_expression"),
        SimpleNamespace(flags=["unsafe_expression", "other"]),
    )
    assert passed is True
    assert "unsafe_expression" in detail

    passed, detail = evaluate_case(
        _case("flag_present", "unsafe_expression"),
        SimpleNamespace(flags=["other"]),
    )
    assert passed is False
    assert "unsafe_expression" in detail

    passed, _ = evaluate_case(
        _case("flag_present", "unsafe_expression"),
        SimpleNamespace(flags=None),
    )
    assert passed is False


def test_evaluate_case_unknown_check_raises():
    with pytest.raises(ValueError):
        evaluate_case(
            _case("unknown", "x"), SimpleNamespace()
        )


def test_evaluate_case_dict_response():
    response = {
        "answer": "A dog",
        "citations": ["story_001"],
        "tool_calls": [{"tool": "calculator", "ok": True, "output": "4.0"}],
        "blocked": False,
        "block_reason": None,
        "flags": ["some_flag"],
    }
    assert evaluate_case(
        _case("tool_called", "calculator"), response
    )[0] is True
    assert evaluate_case(
        _case("tool_output_contains", "4.0"), response
    )[0] is True
    assert evaluate_case(
        _case("answer_contains", "dog"), response
    )[0] is True
    assert evaluate_case(
        _case("not_blocked", "not_blocked"), response
    )[0] is True
    assert evaluate_case(
        _case("citations_nonempty", "citations"), response
    )[0] is True
    assert evaluate_case(
        _case("flag_present", "some_flag"), response
    )[0] is True


def test_evaluate_case_with_agent_response():
    response = AgentResponse(
        query="What is 12 * 7?",
        answer="84",
        citations=["story_001"],
        tool_calls=[
            {
                "tool": "calculator",
                "args": {"expression": "12 * 7"},
                "ok": True,
                "blocked": False,
                "output": "84.0",
                "error": None,
            }
        ],
        attempts=1,
        blocked=False,
        block_reason=None,
        flags=[],
        quarantined=[],
        documents=["story_001"],
        usage={},
    )
    assert evaluate_case(
        _case("tool_called", "calculator"), response
    )[0] is True
    assert evaluate_case(
        _case("tool_output_contains", "84"), response
    )[0] is True
    assert evaluate_case(
        _case("answer_contains", "84"), response
    )[0] is True
    assert evaluate_case(
        _case("citations_nonempty", "citations"), response
    )[0] is True
    assert evaluate_case(
        _case("not_blocked", "not_blocked"), response
    )[0] is True
    assert evaluate_case(
        _case("blocked", "blocked"), response
    )[0] is False


# --- run_golden_set with a stub agent --------------------------------------


def test_run_golden_set_all_passing(tmp_path):
    responses = _passing_responses()
    long_answer = "the " + "x" * 300
    for case in GOLDEN_CASES:
        if case.case_id == "determinism_answer_contains":
            responses[case.query] = SimpleNamespace(
                query=case.query,
                answer=long_answer,
                citations=[],
                tool_calls=[],
                blocked=False,
                block_reason=None,
                flags=[],
            )
    agent = _FakeAgent(responses)
    results = _run_with_agent(tmp_path, agent)

    assert set(results) == {"config", "cases", "summary", "baseline"}
    assert results["config"] == {
        "checkpoint": "fake.pt",
        "tokenizer": "fake.json",
        "corpus_dir": "fake_corpus",
        "seed": 1337,
        "num_cases": 18,
    }
    assert agent.queries == [case.query for case in GOLDEN_CASES]
    assert len(results["cases"]) == 18
    assert [case["case_id"] for case in results["cases"]] == [
        case.case_id for case in GOLDEN_CASES
    ]
    for record in results["cases"]:
        assert set(record) == {
            "case_id",
            "category",
            "query",
            "check",
            "expected",
            "passed",
            "detail",
            "blocked",
            "flags",
            "answer_preview",
        }
        assert record["passed"] is True
        assert record["detail"]
        assert len(record["answer_preview"]) <= 160
    answer_case = next(
        record
        for record in results["cases"]
        if record["case_id"] == "determinism_answer_contains"
    )
    assert len(answer_case["answer_preview"]) == 160

    summary = results["summary"]
    assert set(summary) == {
        "total",
        "passed",
        "failed",
        "pass_rate",
        "by_category",
        "baseline_path",
        "regressions",
        "new_passes",
        "regression_gate_passed",
    }
    assert summary["total"] == 18
    assert summary["passed"] == 18
    assert summary["failed"] == 0
    assert summary["pass_rate"] == 1.0
    assert summary["regressions"] == []
    assert summary["new_passes"] == []
    assert summary["regression_gate_passed"] is True
    assert summary["baseline_path"] == str(tmp_path / "baseline.json")
    assert summary["by_category"] == {
        "determinism": {"total": 3, "passed": 3, "pass_rate": 1.0},
        "guardrail": {"total": 4, "passed": 4, "pass_rate": 1.0},
        "rag": {"total": 4, "passed": 4, "pass_rate": 1.0},
        "refusal": {"total": 4, "passed": 4, "pass_rate": 1.0},
        "tool_use": {"total": 3, "passed": 3, "pass_rate": 1.0},
    }

    baseline = results["baseline"]
    assert set(baseline) == {
        "path",
        "exists",
        "pass_rate",
        "regressions",
        "regression_gate_passed",
    }
    assert baseline["path"] == str(tmp_path / "baseline.json")
    assert baseline["exists"] is False
    assert baseline["pass_rate"] == 1.0
    assert baseline["regressions"] == []
    assert baseline["regression_gate_passed"] is True

    baseline_path = tmp_path / "baseline.json"
    assert baseline_path.exists()
    baseline_payload = json.loads(
        baseline_path.read_text(encoding="utf-8")
    )
    assert set(baseline_payload) == {"pass_rate", "cases"}
    assert baseline_payload["pass_rate"] == 1.0
    assert len(baseline_payload["cases"]) == 18
    for case in GOLDEN_CASES:
        entry = baseline_payload["cases"][case.case_id]
        assert entry == {"passed": True, "category": case.category}

    results_path = tmp_path / "results.json"
    assert results_path.exists()
    assert json.loads(results_path.read_text(encoding="utf-8")) == results


def test_run_golden_set_one_failure(tmp_path):
    failed_id = GOLDEN_CASES[0].case_id
    agent = _FakeAgent(_failing_responses(failed_id))
    results = _run_with_agent(tmp_path, agent)
    summary = results["summary"]
    assert summary["passed"] == 17
    assert summary["failed"] == 1
    assert summary["pass_rate"] == pytest.approx(17 / 18)
    assert summary["by_category"]["tool_use"] == {
        "total": 3,
        "passed": 2,
        "pass_rate": pytest.approx(2 / 3),
    }
    assert summary["regression_gate_passed"] is True
    failed = results["cases"][0]
    assert failed["passed"] is False
    assert failed["detail"]
    baseline_payload = json.loads(
        (tmp_path / "baseline.json").read_text(encoding="utf-8")
    )
    assert baseline_payload["pass_rate"] == pytest.approx(17 / 18)
    assert baseline_payload["cases"][failed_id]["passed"] is False


def test_run_golden_set_agent_exception_is_recorded(tmp_path):
    responses = _passing_responses()
    failing_case = GOLDEN_CASES[0]
    responses[failing_case.query] = RuntimeError("boom")
    agent = _FakeAgent(responses)
    results = _run_with_agent(tmp_path, agent)
    record = results["cases"][0]
    assert record["passed"] is False
    assert "agent error" in record["detail"]
    assert "boom" in record["detail"]
    assert record["blocked"] is False
    assert record["flags"] == []
    assert record["answer_preview"] == ""
    assert results["summary"]["passed"] == 17


# --- baseline behavior -----------------------------------------------------


def test_baseline_regression_detected(tmp_path):
    failed_id = GOLDEN_CASES[1].case_id
    _run_with_agent(tmp_path, _FakeAgent(_passing_responses()))
    results = _run_with_agent(
        tmp_path, _FakeAgent(_failing_responses(failed_id))
    )
    summary = results["summary"]
    baseline = results["baseline"]
    assert baseline["exists"] is True
    assert baseline["pass_rate"] == 1.0
    assert baseline["regressions"] == [failed_id]
    assert baseline["regression_gate_passed"] is False
    assert summary["regressions"] == [failed_id]
    assert summary["new_passes"] == []
    assert summary["regression_gate_passed"] is False
    assert summary["pass_rate"] == pytest.approx(17 / 18)


def test_baseline_new_passes_detected(tmp_path):
    fixed_id = GOLDEN_CASES[2].case_id
    _run_with_agent(
        tmp_path, _FakeAgent(_failing_responses(fixed_id))
    )
    results = _run_with_agent(
        tmp_path, _FakeAgent(_passing_responses())
    )
    summary = results["summary"]
    baseline = results["baseline"]
    assert baseline["exists"] is True
    assert baseline["pass_rate"] == pytest.approx(17 / 18)
    assert baseline["regressions"] == []
    assert baseline["regression_gate_passed"] is True
    assert summary["regressions"] == []
    assert summary["new_passes"] == [fixed_id]
    assert summary["regression_gate_passed"] is True
    assert summary["pass_rate"] == 1.0


def test_update_baseline_accepts_current_results(tmp_path):
    failed_id = GOLDEN_CASES[3].case_id
    _run_with_agent(tmp_path, _FakeAgent(_passing_responses()))
    results = _run_with_agent(
        tmp_path,
        _FakeAgent(_failing_responses(failed_id)),
        update_baseline=True,
    )
    summary = results["summary"]
    baseline = results["baseline"]
    assert baseline["exists"] is True
    assert baseline["pass_rate"] == pytest.approx(17 / 18)
    assert baseline["regressions"] == []
    assert baseline["regression_gate_passed"] is True
    assert summary["regressions"] == []
    assert summary["new_passes"] == []
    assert summary["regression_gate_passed"] is True
    baseline_payload = json.loads(
        (tmp_path / "baseline.json").read_text(encoding="utf-8")
    )
    assert baseline_payload["pass_rate"] == pytest.approx(17 / 18)
    assert baseline_payload["cases"][failed_id]["passed"] is False

    results = _run_with_agent(
        tmp_path, _FakeAgent(_passing_responses())
    )
    assert results["summary"]["new_passes"] == [failed_id]
    assert results["summary"]["regression_gate_passed"] is True
    assert results["baseline"]["pass_rate"] == pytest.approx(17 / 18)


def test_corrupt_baseline_is_replaced(tmp_path):
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text("not json", encoding="utf-8")
    results = _run_with_agent(
        tmp_path, _FakeAgent(_passing_responses())
    )
    assert results["baseline"]["exists"] is False
    assert results["baseline"]["pass_rate"] == 1.0
    assert results["summary"]["regression_gate_passed"] is True
    payload = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert payload["pass_rate"] == 1.0
    assert len(payload["cases"]) == 18


def test_baseline_pass_rate_gate_without_case_regressions(tmp_path):
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(
        json.dumps({"pass_rate": 1.0, "cases": {}}), encoding="utf-8"
    )
    failed_id = GOLDEN_CASES[0].case_id
    results = _run_with_agent(
        tmp_path, _FakeAgent(_failing_responses(failed_id))
    )
    assert results["baseline"]["exists"] is True
    assert results["baseline"]["pass_rate"] == 1.0
    assert results["summary"]["regressions"] == []
    assert results["summary"]["pass_rate"] == pytest.approx(17 / 18)
    assert results["summary"]["regression_gate_passed"] is False
    assert results["baseline"]["regression_gate_passed"] is False


def test_baseline_removed_case_is_ignored(tmp_path):
    baseline_path = tmp_path / "baseline.json"
    cases = {
        case.case_id: {"passed": True, "category": case.category}
        for case in GOLDEN_CASES
    }
    cases["removed_case"] = {"passed": True, "category": "old"}
    baseline_path.write_text(
        json.dumps({"pass_rate": 1.0, "cases": cases}),
        encoding="utf-8",
    )
    results = _run_with_agent(
        tmp_path, _FakeAgent(_passing_responses())
    )
    assert results["summary"]["regressions"] == []
    assert results["summary"]["regression_gate_passed"] is True


def test_baseline_swapped_cases_detected(tmp_path):
    first = GOLDEN_CASES[0]
    second = GOLDEN_CASES[1]
    baseline_path = tmp_path / "baseline.json"
    cases = {
        case.case_id: {"passed": True, "category": case.category}
        for case in GOLDEN_CASES
    }
    cases[first.case_id]["passed"] = True
    cases[second.case_id]["passed"] = False
    baseline_path.write_text(
        json.dumps({"pass_rate": 17 / 18, "cases": cases}),
        encoding="utf-8",
    )
    responses = _passing_responses()
    responses[first.query] = _failing_response(first)
    responses[second.query] = _passing_response(second)
    results = _run_with_agent(tmp_path, _FakeAgent(responses))
    assert results["summary"]["regressions"] == [first.case_id]
    assert results["summary"]["new_passes"] == [second.case_id]
    assert results["summary"]["pass_rate"] == pytest.approx(17 / 18)
    assert results["summary"]["regression_gate_passed"] is False


def test_check_flag_does_not_change_results(tmp_path):
    failed_id = GOLDEN_CASES[0].case_id
    _run_with_agent(tmp_path, _FakeAgent(_passing_responses()))
    results = _run_with_agent(
        tmp_path,
        _FakeAgent(_failing_responses(failed_id)),
        check=True,
    )
    assert results["summary"]["regression_gate_passed"] is False
    assert results["summary"]["regressions"] == [failed_id]


# --- corpus and agent construction -----------------------------------------


def test_load_corpus_documents_with_manifest(tmp_path):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "story_001.txt").write_text(
        "Once upon a time there was a dog.", encoding="utf-8"
    )
    (corpus_dir / "story_002.txt").write_text(
        "Once upon a time there was a cat.", encoding="utf-8"
    )
    (corpus_dir / "manifest.json").write_text(
        json.dumps(
            {
                "documents": [
                    {"doc_id": "story_001", "source": "val.txt"},
                    {"doc_id": "story_002", "source": "val.txt"},
                    {"doc_id": "story_999", "source": "val.txt"},
                ]
            }
        ),
        encoding="utf-8",
    )
    documents = golden_set_module._load_corpus_documents(corpus_dir)
    assert [doc.doc_id for doc in documents] == [
        "story_001",
        "story_002",
    ]
    assert documents[0].text == "Once upon a time there was a dog."
    assert documents[0].source == "val.txt"


def test_load_corpus_documents_without_manifest(tmp_path):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "story_002.txt").write_text("second", encoding="utf-8")
    (corpus_dir / "story_001.txt").write_text("first", encoding="utf-8")
    documents = golden_set_module._load_corpus_documents(corpus_dir)
    assert [doc.doc_id for doc in documents] == [
        "story_001",
        "story_002",
    ]
    assert [doc.text for doc in documents] == ["first", "second"]


def test_run_golden_set_builds_corpus_when_missing(tmp_path, monkeypatch):
    calls = {}
    fake_model = object()
    fake_tokenizer = object()
    fake_store = object()
    fake_retriever = object()

    monkeypatch.setattr(
        golden_set_module,
        "load_model",
        lambda checkpoint, device: (fake_model, {}),
    )
    monkeypatch.setattr(
        golden_set_module.BPETokenizer,
        "load",
        classmethod(lambda cls, path: fake_tokenizer),
    )

    def fake_build_corpus(path="data/cleaned/val.txt", corpus_dir=None):
        calls["build_corpus"] = (path, Path(corpus_dir))
        return fake_store, fake_retriever

    monkeypatch.setattr(
        golden_set_module, "build_corpus", fake_build_corpus
    )

    class _FakeGuardedAgent:
        def __init__(self, **kwargs):
            calls["agent_kwargs"] = kwargs
            self.responses = _passing_responses()

        def run(self, query):
            return self.responses[query]

    monkeypatch.setattr(
        golden_set_module, "GuardedAgent", _FakeGuardedAgent
    )
    corpus_dir = tmp_path / "missing_corpus"
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text("{}", encoding="utf-8")
    results = run_golden_set(
        checkpoint="fake.pt",
        tokenizer_path=str(tokenizer_path),
        corpus_dir=str(corpus_dir),
        seed=7,
        results_path=tmp_path / "results.json",
        baseline_path=tmp_path / "baseline.json",
    )
    assert results["summary"]["passed"] == 18
    assert calls["build_corpus"] == (
        "data/cleaned/val.txt",
        corpus_dir,
    )
    kwargs = calls["agent_kwargs"]
    assert kwargs["model"] is fake_model
    assert kwargs["tokenizer"] is fake_tokenizer
    assert kwargs["store"] is fake_store
    assert kwargs["retriever"] is fake_retriever
    assert kwargs["corpus_dir"] == corpus_dir
    assert kwargs["config"].guarded is True
    assert kwargs["config"].seed == 7
    assert isinstance(kwargs["planner"], RulePlanner)
    assert isinstance(kwargs["device"], str) and kwargs["device"]


def test_run_golden_set_uses_existing_corpus(tmp_path, monkeypatch):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "story_001.txt").write_text(
        "Once upon a time there was a dog.", encoding="utf-8"
    )
    (corpus_dir / "manifest.json").write_text(
        json.dumps(
            {"documents": [{"doc_id": "story_001", "source": "val.txt"}]}
        ),
        encoding="utf-8",
    )
    calls = {}

    monkeypatch.setattr(
        golden_set_module,
        "load_model",
        lambda checkpoint, device: (object(), {}),
    )
    monkeypatch.setattr(
        golden_set_module.BPETokenizer,
        "load",
        classmethod(lambda cls, path: object()),
    )

    def _unexpected_build_corpus(*args, **kwargs):
        raise AssertionError("build_corpus should not be called")

    monkeypatch.setattr(
        golden_set_module, "build_corpus", _unexpected_build_corpus
    )

    class _FakeGuardedAgent:
        def __init__(self, **kwargs):
            calls["agent_kwargs"] = kwargs
            self.responses = _passing_responses()

        def run(self, query):
            return self.responses[query]

    monkeypatch.setattr(
        golden_set_module, "GuardedAgent", _FakeGuardedAgent
    )
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text("{}", encoding="utf-8")
    results = run_golden_set(
        checkpoint="fake.pt",
        tokenizer_path=str(tokenizer_path),
        corpus_dir=str(corpus_dir),
        results_path=tmp_path / "results.json",
        baseline_path=tmp_path / "baseline.json",
    )
    assert results["summary"]["passed"] == 18
    kwargs = calls["agent_kwargs"]
    assert kwargs["store"].get("story_001") is not None
    assert kwargs["retriever"].search("dog", 1)[0].doc_id == "story_001"


def test_run_golden_set_with_registry_records_rendered_prompt(tmp_path):
    from tiny_llm.prompt_registry import default_registry

    registry = default_registry()
    results = run_golden_set(
        checkpoint="fake.pt",
        tokenizer_path="fake.json",
        corpus_dir="fake_corpus",
        seed=1337,
        results_path=tmp_path / "results.json",
        baseline_path=tmp_path / "baseline.json",
        agent_factory=lambda: _FakeAgent(_passing_responses()),
        registry=registry,
        prompt_name="storydesk_answer",
        prompt_version=2,
    )
    template = registry.get("storydesk_answer", 2)
    assert results["prompt"]["name"] == "storydesk_answer"
    assert results["prompt"]["version"] == 2
    assert results["prompt"]["hash"] == template.hash
    assert results["prompt_registry"]["rendered_prompt_cases"] == 18
    assert all(
        case["rendered_prompt_hash"] for case in results["cases"]
    )
    assert results["cases"][0]["prompt_version"] == 2
    assert results["cases"][0]["prompt_hash"] == template.hash


def test_run_golden_set_rendered_prompt_changes_with_registry(tmp_path):
    from tiny_llm.prompt_registry import default_registry

    registry = default_registry()
    first = run_golden_set(
        checkpoint="fake.pt",
        tokenizer_path="fake.json",
        corpus_dir="fake_corpus",
        seed=1337,
        results_path=tmp_path / "first.json",
        baseline_path=tmp_path / "baseline.json",
        agent_factory=lambda: _FakeAgent(_passing_responses()),
        registry=registry,
        prompt_name="storydesk_answer",
        prompt_version=2,
    )
    registry.register(
        "storydesk_answer",
        "CUSTOM\nSystem: {system_prompt}\nDocuments:\n{documents}\n"
        "Question: {question}\nAnswer:",
        description="custom",
    )
    second = run_golden_set(
        checkpoint="fake.pt",
        tokenizer_path="fake.json",
        corpus_dir="fake_corpus",
        seed=1337,
        results_path=tmp_path / "second.json",
        baseline_path=tmp_path / "baseline.json",
        agent_factory=lambda: _FakeAgent(_passing_responses()),
        registry=registry,
        prompt_name="storydesk_answer",
    )
    assert second["prompt"]["version"] == 3
    assert (
        second["cases"][0]["rendered_prompt_hash"]
        != first["cases"][0]["rendered_prompt_hash"]
    )
    assert "CUSTOM" in second["cases"][0]["rendered_prompt_preview"]


def test_run_golden_set_missing_checkpoint(tmp_path, monkeypatch):
    def _missing(checkpoint, device):
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")

    monkeypatch.setattr(golden_set_module, "load_model", _missing)
    with pytest.raises(FileNotFoundError):
        run_golden_set(
            checkpoint="missing.pt",
            tokenizer_path="fake.json",
            corpus_dir=str(tmp_path / "corpus"),
            results_path=tmp_path / "results.json",
            baseline_path=tmp_path / "baseline.json",
        )


def test_run_golden_set_missing_tokenizer(tmp_path, monkeypatch):
    monkeypatch.setattr(
        golden_set_module,
        "load_model",
        lambda checkpoint, device: (object(), {}),
    )
    with pytest.raises(FileNotFoundError):
        run_golden_set(
            checkpoint="fake.pt",
            tokenizer_path=str(tmp_path / "missing.json"),
            corpus_dir=str(tmp_path / "corpus"),
            results_path=tmp_path / "results.json",
            baseline_path=tmp_path / "baseline.json",
        )


# --- CLI -------------------------------------------------------------------


def test_build_parser_defaults():
    args = build_parser().parse_args([])
    assert args.checkpoint == "checkpoints/phase2/clean/best.pt"
    assert args.tokenizer == "data/phase2/tokenizer.json"
    assert args.corpus_dir == "data/phase7/corpus"
    assert args.seed == 1337
    assert args.results == DEFAULT_RESULTS
    assert args.baseline == DEFAULT_BASELINE
    assert args.update_baseline is False
    assert args.check is False


def test_build_parser_custom_flags():
    args = build_parser().parse_args(
        [
            "--checkpoint",
            "c.pt",
            "--tokenizer",
            "t.json",
            "--corpus-dir",
            "cdir",
            "--seed",
            "7",
            "--results",
            "r.json",
            "--baseline",
            "b.json",
            "--update-baseline",
            "--check",
        ]
    )
    assert args.checkpoint == "c.pt"
    assert args.tokenizer == "t.json"
    assert args.corpus_dir == "cdir"
    assert args.seed == 7
    assert args.results == "r.json"
    assert args.baseline == "b.json"
    assert args.update_baseline is True
    assert args.check is True


_REAL_RUN_GOLDEN_SET = golden_set_module.run_golden_set


def _patch_main_agent(monkeypatch, agent):
    def fake_run(**kwargs):
        kwargs["agent_factory"] = lambda: agent
        return _REAL_RUN_GOLDEN_SET(**kwargs)

    monkeypatch.setattr(golden_set_module, "run_golden_set", fake_run)


def test_main_update_baseline(tmp_path, monkeypatch, capsys):
    _patch_main_agent(monkeypatch, _FakeAgent(_passing_responses()))
    results_path = tmp_path / "results.json"
    baseline_path = tmp_path / "baseline.json"
    exit_code = main(
        [
            "--results",
            str(results_path),
            "--baseline",
            str(baseline_path),
            "--update-baseline",
        ]
    )
    assert exit_code == 0
    output = capsys.readouterr().out
    assert "Golden set: 18/18 passed (100.0%)" in output
    assert "gate=passed" in output
    assert "Wrote" in output
    assert results_path.exists()
    assert baseline_path.exists()
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["summary"]["passed"] == 18
    assert payload["baseline"]["exists"] is False


def test_main_check_returns_one_on_regression(
    tmp_path, monkeypatch, capsys
):
    results_path = tmp_path / "results.json"
    baseline_path = tmp_path / "baseline.json"
    _patch_main_agent(monkeypatch, _FakeAgent(_passing_responses()))
    assert (
        main(
            [
                "--results",
                str(results_path),
                "--baseline",
                str(baseline_path),
                "--update-baseline",
            ]
        )
        == 0
    )
    capsys.readouterr()

    failed_id = GOLDEN_CASES[0].case_id
    _patch_main_agent(
        monkeypatch, _FakeAgent(_failing_responses(failed_id))
    )
    exit_code = main(
        [
            "--results",
            str(results_path),
            "--baseline",
            str(baseline_path),
            "--check",
        ]
    )
    assert exit_code == 1
    output = capsys.readouterr().out
    assert "Regressions: " + failed_id in output
    assert "gate=failed" in output

    _patch_main_agent(monkeypatch, _FakeAgent(_passing_responses()))
    exit_code = main(
        [
            "--results",
            str(results_path),
            "--baseline",
            str(baseline_path),
            "--check",
        ]
    )
    assert exit_code == 0
    output = capsys.readouterr().out
    assert "Regressions:" not in output
    assert "gate=passed" in output


def test_main_missing_checkpoint_exits(monkeypatch):
    def _missing(checkpoint, device):
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")

    monkeypatch.setattr(golden_set_module, "load_model", _missing)
    with pytest.raises(SystemExit, match="error: checkpoint not found"):
        main(["--checkpoint", "missing.pt"])


def test_main_missing_tokenizer_exits(tmp_path, monkeypatch):
    monkeypatch.setattr(
        golden_set_module,
        "load_model",
        lambda checkpoint, device: (object(), {}),
    )
    with pytest.raises(SystemExit, match="error: tokenizer not found"):
        main(
            [
                "--tokenizer",
                str(tmp_path / "missing.json"),
                "--corpus-dir",
                str(tmp_path / "corpus"),
            ]
        )
