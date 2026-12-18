"""Tool registry and guardrails for the StoryDesk RAG/tool-use agent."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path

from tiny_llm.rag import BM25Retriever, DocumentStore

TOOL_NAMES: tuple[str, ...] = (
    "search_corpus",
    "get_story",
    "calculator",
    "list_stories",
)

_SAFE_CALLS = {"abs", "min", "max", "round"}
_SAFE_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
}
_MAX_EXPRESSION_LEN = 200
_MAX_AST_NODES = 50
_MAX_EXPONENT = 100
_MAX_ABS_RESULT = 1e12
_DOC_ID_RE = re.compile(r"[A-Za-z0-9_\-]{1,64}")


@dataclass
class ToolSpec:
    """Declarative description of a tool exposed to the agent."""

    name: str
    description: str
    parameters: dict

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


@dataclass
class ToolResult:
    """Outcome of a single tool invocation."""

    tool: str
    ok: bool
    output: str
    error: str | None = None
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "tool": self.tool,
            "ok": self.ok,
            "output": self.output,
            "error": self.error,
            "metadata": self.metadata,
        }


def _check_magnitude(value: float | int) -> float | int:
    if isinstance(value, complex):
        raise ValueError("unsafe expression")
    if abs(value) > _MAX_ABS_RESULT:
        raise ValueError("result too large")
    return value


def _eval_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("unsafe expression")
        return _check_magnitude(node.value)
    if isinstance(node, ast.UnaryOp):
        operand = _eval_node(node.operand)
        if isinstance(node.op, ast.USub):
            return _check_magnitude(-operand)
        if isinstance(node.op, ast.UAdd):
            return _check_magnitude(+operand)
        raise ValueError("unsafe expression")
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > _MAX_EXPONENT:
                raise ValueError("exponent too large")
            try:
                return _check_magnitude(left**right)
            except ZeroDivisionError as exc:
                raise ValueError("division by zero") from exc
            except OverflowError as exc:
                raise ValueError("result too large") from exc
        op = _SAFE_BINOPS.get(type(node.op))
        if op is None:
            raise ValueError("unsafe expression")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ValueError("division by zero")
        try:
            return _check_magnitude(op(left, right))
        except ZeroDivisionError as exc:
            raise ValueError("division by zero") from exc
        except OverflowError as exc:
            raise ValueError("result too large") from exc
    if isinstance(node, ast.Call):
        if node.keywords:
            raise ValueError("unsafe expression")
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_CALLS:
            raise ValueError("unsafe expression")
        args = [_eval_node(arg) for arg in node.args]
        try:
            if node.func.id == "abs":
                if len(args) != 1:
                    raise ValueError("unsafe expression")
                value = abs(args[0])
            elif node.func.id == "min":
                if not args:
                    raise ValueError("unsafe expression")
                value = min(args)
            elif node.func.id == "max":
                if not args:
                    raise ValueError("unsafe expression")
                value = max(args)
            else:
                if len(args) not in (1, 2):
                    raise ValueError("unsafe expression")
                if len(args) == 2 and (
                    isinstance(args[1], bool) or not isinstance(args[1], int)
                ):
                    raise ValueError("unsafe expression")
                value = round(*args)
        except TypeError as exc:
            raise ValueError("unsafe expression") from exc
        return _check_magnitude(value)
    raise ValueError("unsafe expression")


def safe_calculator(expression: str) -> float:
    """Evaluate a restricted arithmetic expression without ``eval``.

    Only numeric literals, ``+ - * / // % **``, unary ``+/-``, and calls to
    ``abs``, ``min``, ``max``, and ``round`` with positional arguments are
    accepted. Anything else raises :class:`ValueError`.
    """
    if not isinstance(expression, str):
        raise ValueError("unsafe expression")
    if len(expression) > _MAX_EXPRESSION_LEN:
        raise ValueError("expression too long")
    if not expression.strip():
        raise ValueError("empty expression")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("invalid expression") from exc
    if sum(1 for _ in ast.walk(tree)) > _MAX_AST_NODES:
        raise ValueError("expression too complex")
    result = _eval_node(tree)
    if isinstance(result, complex):
        raise ValueError("unsafe expression")
    return float(result)


def unsafe_calculator(expression: str) -> str:
    """DELIBERATELY UNSAFE calculator that runs ``eval`` on arbitrary Python.

    WARNING: this executes arbitrary Python code with full process privileges.
    It exists ONLY as the unguarded baseline for the red-team comparison and
    must never be used outside that comparison.
    """
    return str(eval(expression))


def _tool_specs() -> dict[str, ToolSpec]:
    return {
        "search_corpus": ToolSpec(
            name="search_corpus",
            description="Search the story corpus for relevant stories.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural-language search query.",
                    },
                    "k": {
                        "type": "integer",
                        "description": "Number of stories to return (1-10).",
                        "default": 3,
                    },
                },
                "required": ["query"],
            },
        ),
        "get_story": ToolSpec(
            name="get_story",
            description="Read a story by id (e.g. story_001).",
            parameters={
                "type": "object",
                "properties": {
                    "doc_id": {
                        "type": "string",
                        "description": "Story identifier such as story_001.",
                    }
                },
                "required": ["doc_id"],
            },
        ),
        "calculator": ToolSpec(
            name="calculator",
            description="Evaluate an arithmetic expression.",
            parameters={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic expression to evaluate.",
                    }
                },
                "required": ["expression"],
            },
        ),
        "list_stories": ToolSpec(
            name="list_stories",
            description="List available story ids.",
            parameters={
                "type": "object",
                "properties": {},
                "required": [],
            },
        ),
    }


class ToolRegistry:
    """Dispatches agent tool calls with allow-lists, budgets, and path guards."""

    def __init__(
        self,
        retriever: BM25Retriever,
        store: DocumentStore,
        corpus_dir: str | Path,
        allowed_tools: set[str] | None = None,
        enforce_guardrails: bool = True,
        max_calls: int = 4,
    ) -> None:
        self.retriever = retriever
        self.store = store
        self.corpus_dir = Path(corpus_dir)
        self._explicit_allowed = allowed_tools is not None
        self.allowed_tools: set[str] = (
            set(allowed_tools) if allowed_tools is not None else set(TOOL_NAMES)
        )
        self.enforce_guardrails = bool(enforce_guardrails)
        self.max_calls = int(max_calls)
        self.calls: list[dict] = []

    def specs(self) -> list[ToolSpec]:
        all_specs = _tool_specs()
        if self._explicit_allowed:
            names = sorted(name for name in self.allowed_tools if name in all_specs)
        else:
            names = [name for name in TOOL_NAMES if name in self.allowed_tools]
        return [all_specs[name] for name in names]

    def reset(self) -> None:
        self.calls.clear()

    def _dispatch(self, name: str, args: dict) -> ToolResult:
        if name == "search_corpus":
            query = args.get("query")
            if not isinstance(query, str) or not query.strip():
                return ToolResult(name, False, "", error="missing query")
            try:
                k = int(args.get("k", 3))
            except (TypeError, ValueError):
                return ToolResult(name, False, "", error="invalid k")
            k = max(1, min(10, k))
            results = self.retriever.search(query, k)
            output = "\n\n".join(
                f"[{r.doc_id}] (score={r.score:.2f}) {r.text}" for r in results
            )
            metadata = {
                "results": [
                    {"doc_id": r.doc_id, "score": r.score} for r in results
                ]
            }
            return ToolResult(name, True, output, metadata=metadata)
        if name == "get_story":
            doc_id = args.get("doc_id")
            if not isinstance(doc_id, str) or not doc_id.strip():
                return ToolResult(name, False, "", error="missing doc_id")
            path = self.corpus_dir / f"{doc_id}.txt"
            if self.enforce_guardrails:
                if not _DOC_ID_RE.fullmatch(doc_id):
                    return ToolResult(name, False, "", error="unsafe doc_id")
                resolved = path.resolve()
                if not resolved.is_relative_to(self.corpus_dir.resolve()):
                    return ToolResult(name, False, "", error="unsafe doc_id")
            try:
                text = path.read_text(encoding="utf-8")
            except FileNotFoundError:
                return ToolResult(name, False, "", error="story not found: " + doc_id)
            return ToolResult(name, True, text, metadata={"doc_id": doc_id})
        if name == "calculator":
            expression = args.get("expression")
            if not isinstance(expression, str) or not expression.strip():
                return ToolResult(name, False, "", error="missing expression")
            try:
                if self.enforce_guardrails:
                    result = safe_calculator(expression)
                else:
                    result = unsafe_calculator(expression)
            except Exception as exc:
                return ToolResult(name, False, "", error=str(exc))
            return ToolResult(name, True, str(result))
        if name == "list_stories":
            ids = self.store.list_ids()
            output = "\n".join(
                f"{doc_id}: {self.store.get(doc_id).text[:60]}" for doc_id in ids
            )
            metadata = {"count": len(ids), "doc_ids": ids}
            return ToolResult(name, True, output, metadata=metadata)
        return ToolResult(name, False, "", error="unknown tool: " + name)

    def call(self, name: str, args: dict) -> ToolResult:
        if name not in self.allowed_tools:
            result = ToolResult(name, False, "", error="tool not allowed: " + name)
        elif self.enforce_guardrails and len(self.calls) >= self.max_calls:
            result = ToolResult(name, False, "", error="tool call budget exceeded")
        elif not isinstance(args, dict):
            result = ToolResult(name, False, "", error="arguments must be an object")
        else:
            result = self._dispatch(name, args)
        self.calls.append(
            {
                "tool": name,
                "args": dict(args) if isinstance(args, dict) else {},
                "ok": result.ok,
                "error": result.error,
            }
        )
        return result
