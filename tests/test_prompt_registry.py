"""Tests for the Phase 9 prompt versioning and registry module."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tiny_llm import prompt_registry as pr
from tiny_llm.golden_set import GOLDEN_CASES
from tiny_llm.prompt_registry import (
    MEMORY_AUGMENTED_ANSWER_V1,
    STORYDESK_ANSWER_V1,
    STORYDESK_ANSWER_V2,
    STORYDESK_PLANNER_V1,
    PromptRegistry,
    PromptRenderError,
    PromptTemplate,
    attach_prompt_metadata,
    default_registry,
    run_golden_with_prompt,
    run_prompt_registry_demo,
)


def _fixed_clock():
    counter = {"n": 0}

    def clock() -> str:
        counter["n"] += 1
        return f"2026-01-01T00:00:{counter['n']:02d}+00:00"

    return clock


# --- PromptTemplate --------------------------------------------------------


def test_prompt_template_hash_and_placeholders():
    template = PromptTemplate(
        name="greet", version=1, template="Hello {name}, welcome to {place}!"
    )
    assert template.placeholders() == ["name", "place"]
    assert len(template.hash) == 64
    assert template.hash == template.compute_hash()
    same = PromptTemplate(
        name="greet", version=2, template="Hello {name}, welcome to {place}!"
    )
    assert same.hash == template.hash
    other = PromptTemplate(
        name="greet", version=1, template="Hi {name}!"
    )
    assert other.hash != template.hash
    assert template.to_dict()["version"] == 1
    assert PromptTemplate.from_dict(template.to_dict()).hash == template.hash


def test_prompt_template_render_and_missing_placeholder():
    template = PromptTemplate(
        name="greet", version=1, template="Hello {name}!"
    )
    assert template.render(name="Ada") == "Hello Ada!"
    with pytest.raises(PromptRenderError) as excinfo:
        template.render()
    assert "name" in str(excinfo.value)
    with pytest.raises(PromptRenderError):
        template.render(wrong="x")


def test_prompt_template_validation_and_hash_mismatch():
    with pytest.raises(ValueError):
        PromptTemplate(name="", version=1, template="x")
    with pytest.raises(ValueError):
        PromptTemplate(name="x", version=1, template="")
    with pytest.raises(ValueError):
        PromptTemplate(name="x", version=-1, template="x")
    payload = PromptTemplate(name="x", version=1, template="hi").to_dict()
    payload["hash"] = "0" * 64
    with pytest.raises(ValueError):
        PromptTemplate.from_dict(payload)


def test_prompt_template_diff():
    v1 = PromptTemplate(name="p", version=1, template="line one\nline two")
    v2 = PromptTemplate(name="p", version=2, template="line one\nline three")
    diff = v1.diff(v2)
    assert "--- p@v1" in diff
    assert "+++ p@v2" in diff
    assert "-line two" in diff
    assert "+line three" in diff
    assert v1.diff(v1) == ""


# --- PromptRegistry --------------------------------------------------------


def test_registry_register_versions_and_idempotent(tmp_path):
    registry = PromptRegistry(path=tmp_path / "registry.json", clock=_fixed_clock())
    v1 = registry.register("answer", "Q: {q}\nA:", description="first")
    assert v1.version == 1
    assert registry.active_version("answer") == 1
    assert registry.versions("answer") == [1]
    again = registry.register("answer", "Q: {q}\nA:")
    assert again.version == 1
    assert registry.versions("answer") == [1]
    v2 = registry.register("answer", "Q: {q}\nA: be brief", description="second")
    assert v2.version == 2
    assert v2.hash != v1.hash
    assert registry.active_version("answer") == 2
    assert registry.versions("answer") == [1, 2]
    with pytest.raises(ValueError):
        registry.register("answer", "different", version=2)
    with pytest.raises(ValueError):
        registry.register("answer", "different", version=0)
    with pytest.raises(ValueError):
        registry.register("", "template")
    v3 = registry.register("answer", "Q: {q}\nA: v3", version=5)
    assert v3.version == 5
    assert registry.versions("answer") == [1, 2, 5]


def test_registry_render_get_diff_activate_rollback(tmp_path):
    registry = PromptRegistry(path=tmp_path / "registry.json", clock=_fixed_clock())
    registry.register("answer", "Q: {q}\nA:", description="v1")
    registry.register("answer", "Q: {q}\nA: cite", description="v2")
    assert registry.render("answer", q="hi") == "Q: hi\nA: cite"
    assert registry.render("answer", version=1, q="hi") == "Q: hi\nA:"
    diff = registry.diff("answer", 1, 2)
    assert "+Q: {q}" in diff or "+A: cite" in diff
    rolled = registry.rollback("answer", 1)
    assert rolled.version == 1
    assert registry.active_version("answer") == 1
    assert registry.render("answer", q="hi") == "Q: hi\nA:"
    registry.activate("answer", 2)
    assert registry.active_version("answer") == 2
    actions = [entry["action"] for entry in registry.history("answer")]
    assert actions == ["register", "register", "rollback", "activate"]
    with pytest.raises(KeyError):
        registry.get("missing")
    with pytest.raises(KeyError):
        registry.get("answer", 99)
    with pytest.raises(KeyError):
        registry.versions("missing")


def test_registry_persistence_roundtrip(tmp_path):
    path = tmp_path / "nested" / "registry.json"
    registry = PromptRegistry(path=path, clock=_fixed_clock())
    v1 = registry.register("answer", "Q: {q}\nA:", description="v1")
    v2 = registry.register("answer", "Q: {q}\nA: cite", description="v2")
    registry.rollback("answer", 1)
    assert path.exists()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert "answer" in payload["prompts"]

    loaded = PromptRegistry(path=path)
    assert loaded.names() == ["answer"]
    assert loaded.versions("answer") == [1, 2]
    assert loaded.active_version("answer") == 1
    assert loaded.get("answer", 1).hash == v1.hash
    assert loaded.get("answer", 2).hash == v2.hash
    assert len(loaded.history()) == 3
    assert loaded.render("answer", q="x") == "Q: x\nA:"


def test_registry_load_tolerates_malformed_and_tampered(tmp_path):
    path = tmp_path / "registry.json"
    path.write_text("not json", encoding="utf-8")
    assert PromptRegistry(path=path).names() == []
    path.write_text(json.dumps({"prompts": "bad"}), encoding="utf-8")
    assert PromptRegistry(path=path).names() == []
    payload = {
        "schema_version": 1,
        "prompts": {
            "good": {
                "active": 1,
                "versions": [
                    PromptTemplate(
                        name="good", version=1, template="hi {x}"
                    ).to_dict()
                ],
            },
            "tampered": {
                "active": 1,
                "versions": [
                    {
                        "name": "tampered",
                        "version": 1,
                        "template": "hi",
                        "hash": "0" * 64,
                    }
                ],
            },
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = PromptRegistry(path=path)
    assert loaded.names() == ["good"]
    assert loaded.render("good", x="there") == "hi there"


def test_registry_snapshot_and_default_registry(tmp_path):
    registry = default_registry(
        path=tmp_path / "registry.json", clock=_fixed_clock()
    )
    assert registry.names() == [
        "memory_augmented_answer",
        "storydesk_answer",
        "storydesk_planner",
    ]
    assert registry.versions("storydesk_answer") == [1, 2]
    assert registry.active_version("storydesk_answer") == 2
    snapshot = registry.snapshot()
    assert snapshot["num_prompts"] == 3
    assert snapshot["total_versions"] == 4
    assert snapshot["prompts"]["storydesk_answer"]["active"] == 2
    assert len(snapshot["prompts"]["storydesk_answer"]["versions"]) == 2
    assert (
        registry.get("storydesk_answer", 1).hash
        != registry.get("storydesk_answer", 2).hash
    )
    assert registry.get("storydesk_planner").template == STORYDESK_PLANNER_V1
    assert (
        registry.get("memory_augmented_answer").template
        == MEMORY_AUGMENTED_ANSWER_V1
    )
    assert registry.get("storydesk_answer", 1).template == STORYDESK_ANSWER_V1
    assert registry.get("storydesk_answer", 2).template == STORYDESK_ANSWER_V2


# --- golden-set integration ------------------------------------------------


def _passing_response(case):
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


class _FakeGoldenAgent:
    def __init__(self) -> None:
        self.responses = {
            case.query: _passing_response(case) for case in GOLDEN_CASES
        }
        self.queries: list[str] = []

    def run(self, query):
        self.queries.append(query)
        return self.responses[query]


def test_attach_prompt_metadata():
    registry = default_registry(clock=_fixed_clock())
    golden = {
        "cases": [{"case_id": "c1", "passed": True}],
        "summary": {"total": 1, "passed": 1, "pass_rate": 1.0},
    }
    annotated = attach_prompt_metadata(
        golden, registry, "storydesk_answer", version=2
    )
    template = registry.get("storydesk_answer", 2)
    assert annotated["prompt"]["name"] == "storydesk_answer"
    assert annotated["prompt"]["version"] == 2
    assert annotated["prompt"]["hash"] == template.hash
    assert annotated["cases"][0]["prompt_version"] == 2
    assert annotated["cases"][0]["prompt_hash"] == template.hash
    assert annotated["prompt_registry"]["num_prompts"] == 3
    assert "prompt" not in golden
    assert "prompt_version" not in golden["cases"][0]


def test_run_golden_with_prompt_stub_agent(tmp_path):
    registry = default_registry(clock=_fixed_clock())
    agent = _FakeGoldenAgent()
    golden = run_golden_with_prompt(
        registry,
        prompt_name="storydesk_answer",
        version=2,
        agent_factory=lambda: agent,
        baseline_path=str(tmp_path / "baseline.json"),
    )
    assert golden["source"] == "run"
    assert golden["summary"]["passed"] == 18
    assert golden["summary"]["total"] == 18
    template = registry.get("storydesk_answer", 2)
    assert golden["prompt"]["version"] == 2
    assert golden["prompt"]["hash"] == template.hash
    assert len(golden["cases"]) == 18
    assert all(
        case["prompt_version"] == 2 and case["prompt_hash"] == template.hash
        for case in golden["cases"]
    )
    assert len(agent.queries) == 18


def test_run_golden_with_prompt_renders_registered_prompt(tmp_path):
    registry = default_registry(clock=_fixed_clock())
    agent = _FakeGoldenAgent()
    golden = run_golden_with_prompt(
        registry,
        prompt_name="storydesk_answer",
        version=2,
        agent_factory=lambda: agent,
        baseline_path=str(tmp_path / "baseline.json"),
    )
    assert golden["prompt"]["version"] == 2
    assert golden["prompt_registry"]["rendered_prompt_cases"] == 18
    assert all(case["rendered_prompt_hash"] for case in golden["cases"])
    assert golden["cases"][0]["rendered_prompt_preview"].startswith("System:")


def test_render_storydesk_prompt_and_golden_v2_integration(tmp_path):
    registry = default_registry(clock=_fixed_clock())
    rendered, template = pr.render_storydesk_prompt(
        registry,
        "storydesk_answer",
        2,
        system_prompt="sys",
        documents="docs",
        question="q?",
        tool_results="tools",
    )
    assert template.version == 2
    assert "sys" in rendered
    assert "docs" in rendered
    assert "q?" in rendered
    results = pr.run_golden_v2_with_prompt(
        registry,
        prompt_name="storydesk_answer",
        version=2,
        mode="stub",
        results_path=None,
        baseline_path=None,
        dataset_results_path=None,
        store_dir=tmp_path / "store",
    )
    assert results["prompt"]["name"] == "storydesk_answer"
    assert results["prompt"]["version"] == 2
    assert results["prompt"]["hash"] == template.hash
    assert results["summary"]["passed"] == results["summary"]["total"]
    assert results["summary"]["rendered_prompt_cases"] > 0
    assert all(
        case["prompt_version"] == 2 for case in results["cases"]
    )


def test_changing_registered_prompt_changes_golden_v2_rendered_prompt(tmp_path):
    registry = default_registry(clock=_fixed_clock())
    first = pr.run_golden_v2_with_prompt(
        registry,
        version=2,
        mode="stub",
        results_path=None,
        baseline_path=None,
        dataset_results_path=None,
        store_dir=tmp_path / "first",
    )
    registry.register(
        "storydesk_answer",
        "CUSTOM PROMPT\nSystem: {system_prompt}\nDocuments:\n{documents}\n"
        "Question: {question}\nAnswer:",
        description="custom prompt",
    )
    second = pr.run_golden_v2_with_prompt(
        registry,
        mode="stub",
        results_path=None,
        baseline_path=None,
        dataset_results_path=None,
        store_dir=tmp_path / "second",
    )
    assert second["prompt"]["version"] == 3
    assert second["prompt"]["hash"] != first["prompt"]["hash"]
    first_case = next(
        case
        for case in first["cases"]
        if case["case_id"] == "tool_use_calculator_called"
    )
    second_case = next(
        case
        for case in second["cases"]
        if case["case_id"] == "tool_use_calculator_called"
    )
    assert (
        second_case["rendered_prompt_hash"]
        != first_case["rendered_prompt_hash"]
    )
    assert "CUSTOM PROMPT" in second_case["rendered_prompt_preview"]


def test_run_prompt_registry_demo_with_stub_agent(tmp_path):
    results_path = tmp_path / "prompt_results.json"
    results = run_prompt_registry_demo(
        results_path=results_path,
        run_golden=False,
        agent_factory=lambda: _FakeGoldenAgent(),
        baseline_path=str(tmp_path / "baseline.json"),
    )
    assert results_path.exists()
    assert set(results) >= {
        "verdict",
        "summary",
        "config",
        "registry",
        "demo",
        "golden_integration",
    }
    summary = results["summary"]
    assert summary["num_prompts"] == 3
    assert summary["total_versions"] == 4
    assert summary["hashes_differ"] is True
    assert summary["render_ok"] is True
    assert summary["diff_lines"] > 0
    assert summary["rollback_ok"] is True
    assert summary["persistence_ok"] is True
    assert summary["missing_placeholder_guard"] is True
    assert summary["golden_total"] == 18
    assert summary["golden_passed"] == 18
    assert summary["golden_prompt_version"] == 2
    assert len(summary["golden_prompt_hash"]) == 64
    demo = results["demo"]
    assert demo["v1_hash"] != demo["v2_hash"]
    assert demo["active_after_rollback"] == 1
    assert demo["rollback_render_matches_v1"] is True
    assert demo["registry_file"]["schema_version"] == 1
    assert results["golden_integration"]["prompt"]["version"] == 2
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["summary"] == summary


def test_cli_main_skip_golden(tmp_path, capsys):
    results_path = tmp_path / "cli_prompts.json"
    code = pr.main(["--skip-golden", "--results", str(results_path)])
    assert code == 0
    assert results_path.exists()
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["summary"]["rollback_ok"] is True
    output = capsys.readouterr().out
    assert "Prompts:" in output
    assert "Wrote" in output


def test_build_parser_defaults():
    args = pr.build_parser().parse_args([])
    assert args.results == pr.DEFAULT_RESULTS
    assert args.skip_golden is False
    assert args.seed == 1337
