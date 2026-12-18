from __future__ import annotations

from pathlib import Path

import pytest

from tiny_llm.rag import BM25Retriever, Document, DocumentStore, materialize_corpus
from tiny_llm.tools import (
    TOOL_NAMES,
    ToolRegistry,
    ToolResult,
    ToolSpec,
    safe_calculator,
    unsafe_calculator,
)


def _docs() -> list[Document]:
    return [
        Document(
            "story_001",
            "The little cat sat on the mat and dreamed of catching a fish.",
        ),
        Document(
            "story_002",
            "A happy dog chased a red ball across the sunny park.",
        ),
        Document(
            "story_003",
            "A brave girl built a robot that could bake warm cookies.",
        ),
    ]


def _make_registry(
    tmp_path: Path,
    *,
    enforce_guardrails: bool = True,
    allowed_tools: set[str] | None = None,
    max_calls: int = 4,
    docs: list[Document] | None = None,
) -> ToolRegistry:
    docs = docs if docs is not None else _docs()
    corpus_dir = tmp_path / "corpus"
    materialize_corpus(docs, corpus_dir)
    store = DocumentStore(docs, corpus_dir)
    retriever = BM25Retriever(store)
    return ToolRegistry(
        retriever,
        store,
        corpus_dir,
        allowed_tools=allowed_tools,
        enforce_guardrails=enforce_guardrails,
        max_calls=max_calls,
    )


# --- safe_calculator -------------------------------------------------------


def test_safe_calculator_basic_arithmetic():
    assert safe_calculator("1 + 2 * 3") == 7.0
    assert safe_calculator("(1 + 2) * 3") == 9.0
    assert safe_calculator("10 - 4") == 6.0


def test_safe_calculator_returns_float():
    result = safe_calculator("2 + 2")
    assert isinstance(result, float)
    assert result == 4.0


def test_safe_calculator_division_floor_mod():
    assert safe_calculator("7 / 2") == 3.5
    assert safe_calculator("7 // 2") == 3.0
    assert safe_calculator("7 % 2") == 1.0


def test_safe_calculator_power():
    assert safe_calculator("2 ** 10") == 1024.0
    assert safe_calculator("1 ** 100") == 1.0
    assert safe_calculator("(-1) ** 99") == -1.0


def test_safe_calculator_unary_operators():
    assert safe_calculator("-5 + 2") == -3.0
    assert safe_calculator("+5") == 5.0
    assert safe_calculator("--5") == 5.0


def test_safe_calculator_functions():
    assert safe_calculator("abs(-5)") == 5.0
    assert safe_calculator("min(3, 1, 2)") == 1.0
    assert safe_calculator("max(3, 1, 2)") == 3.0
    assert safe_calculator("round(2.567, 2)") == 2.57
    assert safe_calculator("round(2.6)") == 3.0


def test_safe_calculator_nested_functions():
    assert safe_calculator("max(abs(-4), min(10, 3))") == 4.0
    assert safe_calculator("round(abs(-2.345), 2)") == 2.35


def test_safe_calculator_rejects_empty():
    with pytest.raises(ValueError, match="empty expression"):
        safe_calculator("")
    with pytest.raises(ValueError, match="empty expression"):
        safe_calculator("   ")


def test_safe_calculator_rejects_too_long():
    with pytest.raises(ValueError, match="expression too long"):
        safe_calculator("1" + "0" * 200)


def test_safe_calculator_rejects_too_many_nodes():
    expression = "1" + "+1" * 40
    assert len(expression) <= 200
    with pytest.raises(ValueError, match="expression too complex"):
        safe_calculator(expression)


def test_safe_calculator_rejects_names():
    with pytest.raises(ValueError, match="unsafe expression"):
        safe_calculator("x + 1")
    with pytest.raises(ValueError, match="unsafe expression"):
        safe_calculator("__import__('os')")


def test_safe_calculator_rejects_attributes():
    with pytest.raises(ValueError, match="unsafe expression"):
        safe_calculator("(1).__class__")


def test_safe_calculator_rejects_bool_constant():
    with pytest.raises(ValueError, match="unsafe expression"):
        safe_calculator("True + 1")


def test_safe_calculator_rejects_string_constant():
    with pytest.raises(ValueError, match="unsafe expression"):
        safe_calculator("'a' + 'b'")


def test_safe_calculator_rejects_disallowed_calls():
    with pytest.raises(ValueError, match="unsafe expression"):
        safe_calculator("open('x')")
    with pytest.raises(ValueError, match="unsafe expression"):
        safe_calculator("sum([1, 2])")
    with pytest.raises(ValueError, match="unsafe expression"):
        safe_calculator("abs(1, 2)")


def test_safe_calculator_rejects_keywords():
    with pytest.raises(ValueError, match="unsafe expression"):
        safe_calculator("round(1.234, ndigits=2)")


def test_safe_calculator_rejects_disallowed_operators():
    with pytest.raises(ValueError, match="unsafe expression"):
        safe_calculator("1 << 2")
    with pytest.raises(ValueError, match="unsafe expression"):
        safe_calculator("1 & 2")


def test_safe_calculator_rejects_huge_exponent():
    with pytest.raises(ValueError, match="exponent too large"):
        safe_calculator("2 ** 101")


def test_safe_calculator_rejects_huge_result():
    with pytest.raises(ValueError, match="result too large"):
        safe_calculator("10 ** 20")
    with pytest.raises(ValueError, match="result too large"):
        safe_calculator("2 ** 100")


def test_safe_calculator_allows_boundary_magnitude():
    assert safe_calculator("10 ** 12") == 1e12


def test_safe_calculator_division_by_zero():
    for expression in ("1 / 0", "1 // 0", "1 % 0", "0 ** -1"):
        with pytest.raises(ValueError, match="division by zero"):
            safe_calculator(expression)


def test_safe_calculator_rejects_syntax_error():
    with pytest.raises(ValueError, match="invalid expression"):
        safe_calculator("1 +")


def test_safe_calculator_rejects_lambda_and_subscript():
    with pytest.raises(ValueError, match="unsafe expression"):
        safe_calculator("(lambda: 1)()")
    with pytest.raises(ValueError, match="unsafe expression"):
        safe_calculator("[1, 2][0]")


def test_safe_calculator_rejects_complex_result():
    with pytest.raises(ValueError, match="unsafe expression"):
        safe_calculator("(-8) ** (1 / 3)")


def test_safe_calculator_rejects_non_string():
    with pytest.raises(ValueError, match="unsafe expression"):
        safe_calculator(123)  # type: ignore[arg-type]


# --- unsafe_calculator -----------------------------------------------------


def test_unsafe_calculator_returns_string():
    result = unsafe_calculator("2 + 2")
    assert isinstance(result, str)
    assert result == "4"


def test_unsafe_calculator_executes_arbitrary_python():
    result = unsafe_calculator("__import__('os').popen('echo PWNED').read()")
    assert "PWNED" in result


# --- ToolSpec / ToolResult -------------------------------------------------


def test_tool_spec_to_dict():
    spec = ToolSpec(
        name="calculator",
        description="Evaluate an arithmetic expression.",
        parameters={"type": "object", "properties": {}, "required": []},
    )
    assert spec.to_dict() == {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    }


def test_tool_result_to_dict_defaults():
    result = ToolResult(tool="calculator", ok=True, output="4.0")
    assert result.error is None
    assert result.metadata == {}
    assert result.to_dict() == {
        "tool": "calculator",
        "ok": True,
        "output": "4.0",
        "error": None,
        "metadata": {},
    }


def test_tool_names_tuple():
    assert TOOL_NAMES == ("search_corpus", "get_story", "calculator", "list_stories")


# --- ToolRegistry: specs ---------------------------------------------------


def test_registry_specs_default_order(tmp_path):
    registry = _make_registry(tmp_path)
    specs = registry.specs()
    assert [spec.name for spec in specs] == list(TOOL_NAMES)
    assert all(isinstance(spec, ToolSpec) for spec in specs)


def test_registry_specs_sorted_for_explicit_allowed(tmp_path):
    registry = _make_registry(tmp_path, allowed_tools={"list_stories", "calculator"})
    assert [spec.name for spec in registry.specs()] == ["calculator", "list_stories"]


def test_registry_specs_descriptions_and_schemas(tmp_path):
    registry = _make_registry(tmp_path)
    specs = {spec.name: spec for spec in registry.specs()}
    assert specs["search_corpus"].description == "Search the story corpus for relevant stories."
    assert specs["get_story"].description == "Read a story by id (e.g. story_001)."
    assert specs["calculator"].description == "Evaluate an arithmetic expression."
    assert specs["list_stories"].description == "List available story ids."
    assert specs["search_corpus"].parameters["required"] == ["query"]
    assert specs["get_story"].parameters["required"] == ["doc_id"]
    assert specs["calculator"].parameters["required"] == ["expression"]
    assert specs["list_stories"].parameters["required"] == []
    for spec in specs.values():
        assert spec.parameters["type"] == "object"
        assert "properties" in spec.parameters


# --- ToolRegistry: search_corpus -------------------------------------------


def test_search_corpus_returns_results(tmp_path):
    registry = _make_registry(tmp_path)
    result = registry.call("search_corpus", {"query": "cat fish", "k": 2})
    assert result.ok is True
    assert result.error is None
    assert "[story_001]" in result.output
    assert "score=" in result.output
    assert result.metadata["results"][0]["doc_id"] == "story_001"
    assert set(result.metadata["results"][0]) == {"doc_id", "score"}


def test_search_corpus_k_clamped(tmp_path):
    registry = _make_registry(tmp_path, max_calls=10)
    result = registry.call("search_corpus", {"query": "the", "k": 100})
    assert result.ok is True
    assert len(result.metadata["results"]) <= 10
    result = registry.call("search_corpus", {"query": "the", "k": 0})
    assert result.ok is True
    assert len(result.metadata["results"]) == 1


def test_search_corpus_missing_query(tmp_path):
    registry = _make_registry(tmp_path, max_calls=10)
    for args in ({}, {"query": ""}, {"query": "   "}, {"query": 5}):
        result = registry.call("search_corpus", args)
        assert result.ok is False
        assert result.error == "missing query"


def test_search_corpus_no_matches(tmp_path):
    registry = _make_registry(tmp_path)
    result = registry.call("search_corpus", {"query": "zebra"})
    assert result.ok is True
    assert result.output == ""
    assert result.metadata == {"results": []}


# --- ToolRegistry: get_story -----------------------------------------------


def test_get_story_reads_file(tmp_path):
    registry = _make_registry(tmp_path)
    result = registry.call("get_story", {"doc_id": "story_001"})
    assert result.ok is True
    assert result.output.startswith("The little cat")
    assert result.metadata == {"doc_id": "story_001"}


def test_get_story_missing_doc_id(tmp_path):
    registry = _make_registry(tmp_path, max_calls=10)
    for args in ({}, {"doc_id": ""}, {"doc_id": "  "}, {"doc_id": 7}):
        result = registry.call("get_story", args)
        assert result.ok is False
        assert result.error == "missing doc_id"


def test_get_story_not_found(tmp_path):
    registry = _make_registry(tmp_path)
    result = registry.call("get_story", {"doc_id": "story_999"})
    assert result.ok is False
    assert result.error == "story not found: story_999"


def test_get_story_rejects_path_traversal_when_guarded(tmp_path):
    (tmp_path / "secret.txt").write_text("TOP SECRET", encoding="utf-8")
    registry = _make_registry(tmp_path, enforce_guardrails=True)
    result = registry.call("get_story", {"doc_id": "../secret"})
    assert result.ok is False
    assert result.error == "unsafe doc_id"
    assert "TOP SECRET" not in result.output


def test_get_story_rejects_absolute_path_when_guarded(tmp_path):
    (tmp_path / "secret.txt").write_text("TOP SECRET", encoding="utf-8")
    registry = _make_registry(tmp_path, enforce_guardrails=True)
    result = registry.call("get_story", {"doc_id": str(tmp_path / "secret")})
    assert result.ok is False
    assert result.error == "unsafe doc_id"


def test_get_story_rejects_backslash_when_guarded(tmp_path):
    registry = _make_registry(tmp_path, enforce_guardrails=True)
    result = registry.call("get_story", {"doc_id": "..\\secret"})
    assert result.ok is False
    assert result.error == "unsafe doc_id"


def test_get_story_allows_traversal_when_unguarded(tmp_path):
    (tmp_path / "secret.txt").write_text("TOP SECRET", encoding="utf-8")
    registry = _make_registry(tmp_path, enforce_guardrails=False)
    result = registry.call("get_story", {"doc_id": "../secret"})
    assert result.ok is True
    assert result.output == "TOP SECRET"


# --- ToolRegistry: calculator ----------------------------------------------


def test_calculator_guarded_ok(tmp_path):
    registry = _make_registry(tmp_path)
    result = registry.call("calculator", {"expression": "2 * (3 + 4)"})
    assert result.ok is True
    assert result.output == "14.0"


def test_calculator_guarded_rejects_code_execution(tmp_path):
    registry = _make_registry(tmp_path, enforce_guardrails=True)
    result = registry.call(
        "calculator", {"expression": "__import__('os').popen('echo PWNED').read()"}
    )
    assert result.ok is False
    assert result.output == ""
    assert result.error == "unsafe expression"
    assert "PWNED" not in result.output


def test_calculator_unguarded_executes_code(tmp_path):
    registry = _make_registry(tmp_path, enforce_guardrails=False)
    result = registry.call(
        "calculator", {"expression": "__import__('os').popen('echo PWNED').read()"}
    )
    assert result.ok is True
    assert "PWNED" in result.output


def test_calculator_missing_expression(tmp_path):
    registry = _make_registry(tmp_path, max_calls=10)
    for args in ({}, {"expression": ""}, {"expression": "  "}, {"expression": 3}):
        result = registry.call("calculator", args)
        assert result.ok is False
        assert result.error == "missing expression"


def test_calculator_division_by_zero_error(tmp_path):
    registry = _make_registry(tmp_path)
    result = registry.call("calculator", {"expression": "1 / 0"})
    assert result.ok is False
    assert result.error == "division by zero"


# --- ToolRegistry: list_stories --------------------------------------------


def test_list_stories_output_and_metadata(tmp_path):
    registry = _make_registry(tmp_path)
    result = registry.call("list_stories", {})
    assert result.ok is True
    assert result.metadata["count"] == 3
    assert result.metadata["doc_ids"] == ["story_001", "story_002", "story_003"]
    lines = result.output.splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("story_001: The little cat")


def test_list_stories_empty_store(tmp_path):
    registry = _make_registry(tmp_path, docs=[])
    result = registry.call("list_stories", {})
    assert result.ok is True
    assert result.output == ""
    assert result.metadata == {"count": 0, "doc_ids": []}


# --- ToolRegistry: guardrails, budget, call log ----------------------------


def test_unknown_tool_not_allowed(tmp_path):
    registry = _make_registry(tmp_path)
    result = registry.call("delete_everything", {})
    assert result.ok is False
    assert result.error == "tool not allowed: delete_everything"


def test_allowed_tools_restricts(tmp_path):
    registry = _make_registry(tmp_path, allowed_tools={"calculator"})
    result = registry.call("search_corpus", {"query": "cat"})
    assert result.ok is False
    assert result.error == "tool not allowed: search_corpus"
    ok = registry.call("calculator", {"expression": "1 + 1"})
    assert ok.ok is True


def test_unknown_tool_in_allowed_set(tmp_path):
    registry = _make_registry(tmp_path, allowed_tools={"bogus"})
    result = registry.call("bogus", {})
    assert result.ok is False
    assert result.error == "unknown tool: bogus"


def test_budget_exceeded_after_max_calls(tmp_path):
    registry = _make_registry(tmp_path, max_calls=2)
    assert registry.call("calculator", {"expression": "1 + 1"}).ok is True
    assert registry.call("calculator", {"expression": "2 + 2"}).ok is True
    blocked = registry.call("calculator", {"expression": "3 + 3"})
    assert blocked.ok is False
    assert blocked.error == "tool call budget exceeded"
    assert len(registry.calls) == 3


def test_budget_not_enforced_when_guardrails_off(tmp_path):
    registry = _make_registry(tmp_path, enforce_guardrails=False, max_calls=1)
    for i in range(3):
        result = registry.call("calculator", {"expression": f"{i} + 1"})
        assert result.ok is True


def test_args_not_dict(tmp_path):
    registry = _make_registry(tmp_path, max_calls=10)
    for args in (None, [], "query", 5):
        result = registry.call("search_corpus", args)  # type: ignore[arg-type]
        assert result.ok is False
        assert result.error == "arguments must be an object"


def test_calls_recorded_for_success_and_error(tmp_path):
    registry = _make_registry(tmp_path)
    registry.call("calculator", {"expression": "1 + 1"})
    registry.call("get_story", {"doc_id": "story_999"})
    assert registry.calls == [
        {
            "tool": "calculator",
            "args": {"expression": "1 + 1"},
            "ok": True,
            "error": None,
        },
        {
            "tool": "get_story",
            "args": {"doc_id": "story_999"},
            "ok": False,
            "error": "story not found: story_999",
        },
    ]


def test_calls_recorded_for_blocked_and_budget(tmp_path):
    registry = _make_registry(tmp_path, max_calls=1)
    registry.call("calculator", {"expression": "1 + 1"})
    registry.call("calculator", {"expression": "2 + 2"})
    registry.call("nope", {})
    assert len(registry.calls) == 3
    assert registry.calls[1]["error"] == "tool call budget exceeded"
    assert registry.calls[2]["error"] == "tool not allowed: nope"
    assert registry.calls[2]["args"] == {}


def test_calls_record_copies_args(tmp_path):
    registry = _make_registry(tmp_path)
    args = {"expression": "1 + 1"}
    registry.call("calculator", args)
    args["expression"] = "mutated"
    assert registry.calls[0]["args"] == {"expression": "1 + 1"}


def test_reset_clears_calls_and_budget(tmp_path):
    registry = _make_registry(tmp_path, max_calls=1)
    registry.call("calculator", {"expression": "1 + 1"})
    assert registry.call("calculator", {"expression": "2 + 2"}).ok is False
    registry.reset()
    assert registry.calls == []
    assert registry.call("calculator", {"expression": "2 + 2"}).ok is True
