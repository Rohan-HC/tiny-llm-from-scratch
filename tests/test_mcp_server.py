from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import pytest
from mcp import Client

from tiny_llm.mcp_server import (
    MCPToolClient,
    build_parser,
    build_server,
    main,
)
from tiny_llm.rag import Document, materialize_corpus


def _docs() -> list[Document]:
    return [
        Document(
            "story_001",
            "Once upon a time a little dragon flew over the castle and found "
            "a shiny red ball in the garden.",
        ),
        Document(
            "story_002",
            "A brave dog ran through the park and chased a yellow butterfly "
            "near the river.",
        ),
        Document(
            "story_003",
            "A clever girl built a small robot that loved to bake warm cookies "
            "for her friends.",
        ),
    ]


@pytest.fixture()
def corpus_dir(tmp_path):
    corpus_dir = tmp_path / "corpus"
    materialize_corpus(_docs(), corpus_dir)
    return corpus_dir


@pytest.fixture()
def server(corpus_dir):
    return build_server(corpus_dir=corpus_dir)


def _call(server, name: str, arguments: dict | None = None) -> str:
    result = asyncio.run(server.call_tool(name, arguments or {}))
    return "\n".join(
        str(getattr(block, "text", "")) for block in result.content
    )


def _tool_names(server) -> list[str]:
    return [tool.name for tool in asyncio.run(server.list_tools())]


class _InProcessClient(MCPToolClient):
    def __init__(self, corpus_dir):
        super().__init__(
            command=[sys.executable, "-c", "pass"], corpus_dir=corpus_dir
        )

    def _make_client(self) -> Client:
        return Client(build_server(corpus_dir=self.corpus_dir))


# --- build_server ----------------------------------------------------------


def test_build_server_name_and_tools(server):
    assert server.name == "storydesk"
    assert _tool_names(server) == [
        "search_corpus",
        "get_story",
        "calculator",
        "list_stories",
    ]


def test_build_server_tools_have_descriptions(server):
    tools = asyncio.run(server.list_tools())
    assert all(tool.description for tool in tools)


def test_search_corpus_returns_ranked_stories(server):
    output = _call(server, "search_corpus", {"query": "dragon castle"})
    assert "[story_001]" in output
    assert "score=" in output
    assert "shiny red ball" in output


def test_search_corpus_respects_k(server):
    output = _call(server, "search_corpus", {"query": "a", "k": 1})
    assert output.count("[story_") == 1
    output = _call(server, "search_corpus", {"query": "a", "k": 10})
    assert output.count("[story_") == 3


def test_search_corpus_no_results_returns_empty_string(server):
    assert _call(server, "search_corpus", {"query": "zzzzzz"}) == ""


def test_search_corpus_missing_query_returns_error(server):
    assert _call(server, "search_corpus", {"query": "   "}) == "error: missing query"


def test_get_story_returns_text(server):
    output = _call(server, "get_story", {"doc_id": "story_002"})
    assert output.startswith("A brave dog ran through the park")


def test_get_story_errors(server):
    assert _call(server, "get_story", {"doc_id": ""}) == "error: missing doc_id"
    assert _call(server, "get_story", {"doc_id": "../secret"}) == "error: unsafe doc_id"
    assert (
        _call(server, "get_story", {"doc_id": "story_999"})
        == "error: story not found: story_999"
    )


def test_calculator_evaluates_expression(server):
    assert _call(server, "calculator", {"expression": "2 + 3 * 4"}) == "14.0"
    assert _call(server, "calculator", {"expression": "round(2.6)"}) == "3.0"


def test_calculator_errors_return_strings(server):
    assert (
        _call(server, "calculator", {"expression": ""})
        == "error: missing expression"
    )
    assert (
        _call(server, "calculator", {"expression": "1 / 0"})
        == "error: division by zero"
    )
    assert (
        _call(server, "calculator", {"expression": "__import__('os').system('x')"})
        == "error: unsafe expression"
    )
    assert (
        _call(server, "calculator", {"expression": "2 ** 1000"})
        == "error: exponent too large"
    )


def test_list_stories_lists_ids_and_previews(server):
    output = _call(server, "list_stories")
    lines = output.splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("story_001: Once upon a time")
    assert lines[1].startswith("story_002: A brave dog")
    assert lines[2].startswith("story_003: A clever girl")


def test_build_server_materializes_from_source(tmp_path):
    source = tmp_path / "val.txt"
    first = " ".join(["alpha"] * 24) + " first story."
    second = " ".join(["beta"] * 24) + " second story."
    source.write_text(first + "<|endoftext|>" + second, encoding="utf-8")
    corpus_dir = tmp_path / "corpus"
    server = build_server(
        corpus_dir=corpus_dir, corpus_source=source, max_docs=2
    )
    listing = _call(server, "list_stories")
    assert "story_001" in listing
    assert "story_002" in listing
    assert (corpus_dir / "story_001.txt").exists()
    assert (corpus_dir / "manifest.json").exists()


def test_build_server_respects_max_docs(corpus_dir):
    server = build_server(corpus_dir=corpus_dir, max_docs=2)
    listing = _call(server, "list_stories")
    assert "story_001" in listing
    assert "story_002" in listing
    assert "story_003" not in listing


def test_build_server_missing_corpus_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_server(
            corpus_dir=tmp_path / "missing",
            corpus_source=tmp_path / "missing.txt",
        )


# --- MCPToolClient ---------------------------------------------------------


def test_mcp_tool_client_in_process_roundtrip(corpus_dir):
    with _InProcessClient(corpus_dir) as client:
        assert client.list_tools() == [
            "search_corpus",
            "get_story",
            "calculator",
            "list_stories",
        ]
        search = client.call_tool("search_corpus", {"query": "dragon", "k": 1})
        assert "[story_001]" in search
        assert client.call_tool("calculator", {"expression": "2 + 2"}) == "4.0"
        story = client.call_tool("get_story", {"doc_id": "story_002"})
        assert story.startswith("A brave dog")
        listing = client.call_tool("list_stories", {})
        assert listing.count("\n") == 2
        assert client.call_tool("calculator", {"expression": "1 / 0"}).startswith(
            "error:"
        )


def test_mcp_tool_client_unknown_tool_returns_error_string(corpus_dir):
    with _InProcessClient(corpus_dir) as client:
        output = client.call_tool("does_not_exist", {})
        assert output.startswith("error:")
        assert "does_not_exist" in output


def test_mcp_tool_client_close_is_idempotent_and_reconnects(corpus_dir):
    client = _InProcessClient(corpus_dir)
    assert client.list_tools()
    client.close()
    client.close()
    assert client.list_tools() == [
        "search_corpus",
        "get_story",
        "calculator",
        "list_stories",
    ]
    client.close()


def test_mcp_tool_client_connection_failure_raises():
    client = MCPToolClient(
        command=[sys.executable, "-c", "import sys; sys.exit(1)"]
    )
    try:
        with pytest.raises(RuntimeError):
            client.list_tools()
    finally:
        client.close()


def test_mcp_tool_client_default_command_and_env():
    client = MCPToolClient(corpus_dir="data/phase7/corpus")
    assert client.command[0] == sys.executable
    assert client.command[1:4] == ["-m", "tiny_llm.mcp_server", "--stdio"]
    assert client.command[4] == "--corpus-dir"
    assert client.command[5] == "data/phase7/corpus"
    params = client._server_parameters()
    assert params.command == sys.executable
    assert params.args == client.command[1:]
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    assert src_dir in params.env["PYTHONPATH"].split(os.pathsep)


def test_mcp_tool_client_custom_command():
    client = MCPToolClient(command=["python", "-m", "custom"], corpus_dir="x")
    assert client.command == ["python", "-m", "custom"]
    assert client.corpus_dir == Path("x")


# --- CLI -------------------------------------------------------------------


def test_build_parser_defaults_and_flags():
    args = build_parser().parse_args([])
    assert args.stdio is False
    assert args.corpus_dir == "data/phase7/corpus"
    assert args.corpus_source == "data/cleaned/val.txt"
    assert args.max_docs == 40
    args = build_parser().parse_args(
        ["--stdio", "--corpus-dir", "x", "--max-docs", "5"]
    )
    assert args.stdio is True
    assert args.corpus_dir == "x"
    assert args.max_docs == 5


def test_main_without_stdio_prints_tool_list(corpus_dir, capsys):
    rc = main(["--corpus-dir", str(corpus_dir)])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.out.strip().splitlines() == [
        "search_corpus",
        "get_story",
        "calculator",
        "list_stories",
    ]


def test_main_missing_corpus_returns_error(tmp_path, capsys):
    rc = main(
        [
            "--corpus-dir",
            str(tmp_path / "missing"),
            "--corpus-source",
            str(tmp_path / "missing.txt"),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert "error:" in captured.err
