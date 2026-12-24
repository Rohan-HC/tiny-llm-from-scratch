"""StoryDesk MCP server and synchronous MCP tool client.

The server exposes the four StoryDesk tools (``search_corpus``, ``get_story``,
``calculator``, and ``list_stories``) over the Model Context Protocol using the
installed ``mcp`` package's :class:`MCPServer`. Tool failures are returned as
``"error: ..."`` strings instead of raising.

:class:`MCPToolClient` wraps the async MCP client session behind a synchronous
API so the rest of the project can call the server over stdio (or an in-process
transport in tests) without managing an event loop.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import json
import os
import re
import sys
import threading
from pathlib import Path

from mcp import Client
from mcp.client.stdio import StdioServerParameters
from mcp.server.mcpserver import MCPServer

from .rag import (
    BM25Retriever,
    Document,
    DocumentStore,
    load_stories,
    materialize_corpus,
)
from .tools import safe_calculator

SERVER_NAME = "storydesk"
_DOC_ID_RE = re.compile(r"[A-Za-z0-9_\-]{1,64}")


def _load_materialized(corpus_dir: Path, max_docs: int) -> list[Document]:
    if not corpus_dir.exists():
        return []
    documents: list[Document] = []
    manifest_path = corpus_dir / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = {}
        entries = manifest.get("documents", []) if isinstance(manifest, dict) else []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            doc_id = entry.get("doc_id")
            if not isinstance(doc_id, str):
                continue
            path = corpus_dir / f"{doc_id}.txt"
            if path.exists():
                documents.append(
                    Document(
                        doc_id=doc_id,
                        text=path.read_text(encoding="utf-8"),
                        source=str(entry.get("source", path)),
                    )
                )
    if not documents:
        for path in sorted(corpus_dir.glob("*.txt")):
            documents.append(
                Document(
                    doc_id=path.stem,
                    text=path.read_text(encoding="utf-8"),
                    source=str(path),
                )
            )
    return documents[: max(0, max_docs)]


def _build_store_and_retriever(
    corpus_dir: str | Path,
    corpus_source: str | Path,
    max_docs: int,
) -> tuple[DocumentStore, BM25Retriever]:
    corpus_path = Path(corpus_dir)
    source_path = Path(corpus_source)
    has_materialized = corpus_path.exists() and any(corpus_path.glob("*.txt"))
    if has_materialized:
        documents = _load_materialized(corpus_path, max_docs)
    elif source_path.exists():
        documents = load_stories(source_path, max_docs=max_docs)
        materialize_corpus(documents, corpus_path)
    else:
        raise FileNotFoundError(
            f"story corpus not found: {corpus_path} or {source_path}"
        )
    store = DocumentStore(documents, corpus_path)
    retriever = BM25Retriever(store)
    return store, retriever


def build_server(
    corpus_dir: str | Path = "data/phase7/corpus",
    corpus_source: str | Path = "data/cleaned/val.txt",
    max_docs: int = 40,
) -> MCPServer:
    """Build the ``storydesk`` MCP server with the four StoryDesk tools."""
    store, retriever = _build_store_and_retriever(
        corpus_dir, corpus_source, max_docs
    )
    server = MCPServer(
        name=SERVER_NAME,
        instructions=(
            "StoryDesk tools for searching and reading a small story corpus "
            "and evaluating arithmetic expressions."
        ),
    )

    @server.tool()
    def search_corpus(query: str, k: int = 3) -> str:
        """Search the story corpus for relevant stories."""
        try:
            if not isinstance(query, str) or not query.strip():
                return "error: missing query"
            try:
                limit = int(k)
            except (TypeError, ValueError):
                return "error: invalid k"
            limit = max(1, min(10, limit))
            results = retriever.search(query, limit)
            return "\n\n".join(
                f"[{result.doc_id}] (score={result.score:.2f}) {result.text}"
                for result in results
            )
        except Exception as exc:  # noqa: BLE001 - tools return error strings
            return f"error: {exc}"

    @server.tool()
    def get_story(doc_id: str) -> str:
        """Read a story by id (e.g. story_001)."""
        try:
            if not isinstance(doc_id, str) or not doc_id.strip():
                return "error: missing doc_id"
            if not _DOC_ID_RE.fullmatch(doc_id):
                return "error: unsafe doc_id"
            document = store.get(doc_id)
            if document is None:
                return f"error: story not found: {doc_id}"
            return document.text
        except Exception as exc:  # noqa: BLE001 - tools return error strings
            return f"error: {exc}"

    @server.tool()
    def calculator(expression: str) -> str:
        """Evaluate an arithmetic expression."""
        try:
            if not isinstance(expression, str) or not expression.strip():
                return "error: missing expression"
            return str(safe_calculator(expression))
        except Exception as exc:  # noqa: BLE001 - tools return error strings
            return f"error: {exc}"

    @server.tool()
    def list_stories() -> str:
        """List available story ids."""
        try:
            lines: list[str] = []
            for doc_id in store.list_ids():
                document = store.get(doc_id)
                preview = document.text[:60] if document is not None else ""
                lines.append(f"{doc_id}: {preview}")
            return "\n".join(lines)
        except Exception as exc:  # noqa: BLE001 - tools return error strings
            return f"error: {exc}"

    return server


class MCPToolClient:
    """Synchronous client for the StoryDesk MCP server.

    By default the client launches ``python -m tiny_llm.mcp_server --stdio``
    with ``src`` on ``PYTHONPATH``. Tests can subclass and override
    :meth:`_make_client` to connect to an in-process :class:`MCPServer`.
    """

    def __init__(
        self,
        command: list[str] | None = None,
        corpus_dir: str | Path = "data/phase7/corpus",
    ) -> None:
        self.corpus_dir = Path(corpus_dir)
        if command is None:
            command = [
                sys.executable,
                "-m",
                "tiny_llm.mcp_server",
                "--stdio",
                "--corpus-dir",
                str(corpus_dir),
            ]
        self.command = [str(part) for part in command]
        self._cwd = Path.cwd()
        self._connect_timeout = 60.0
        self._call_timeout = 60.0
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._queue: asyncio.Queue | None = None
        self._ready = threading.Event()
        self._startup_error: BaseException | None = None
        self._serve_error: BaseException | None = None
        self._client: Client | None = None

    def _server_parameters(self) -> StdioServerParameters:
        env = dict(os.environ)
        src_dir = str(Path(__file__).resolve().parent.parent)
        existing = env.get("PYTHONPATH", "")
        parts = [src_dir]
        if existing:
            parts.extend(part for part in existing.split(os.pathsep) if part)
        ordered: list[str] = []
        seen: set[str] = set()
        for part in parts:
            if part not in seen:
                seen.add(part)
                ordered.append(part)
        env["PYTHONPATH"] = os.pathsep.join(ordered)
        return StdioServerParameters(
            command=self.command[0],
            args=self.command[1:],
            env=env,
            cwd=str(self._cwd),
        )

    def _make_client(self) -> Client:
        return Client(self._server_parameters())

    def _thread_main(self) -> None:
        loop = self._loop
        if loop is None:
            return
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._serve())
        except BaseException as exc:  # noqa: BLE001 - surfaced to callers
            self._serve_error = exc
            if not self._ready.is_set():
                self._startup_error = exc
                self._ready.set()
        finally:
            try:
                pending = [task for task in asyncio.all_tasks(loop) if not task.done()]
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(
                        asyncio.gather(*pending, return_exceptions=True)
                    )
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass
            loop.close()

    async def _serve(self) -> None:
        queue = self._queue
        if queue is None:
            return
        try:
            async with self._make_client() as client:
                self._client = client
                self._ready.set()
                while True:
                    fn, future = await queue.get()
                    if fn is None:
                        break
                    try:
                        result = await fn(client)
                    except BaseException as exc:  # noqa: BLE001 - forwarded
                        if not future.done():
                            future.set_exception(exc)
                    else:
                        if not future.done():
                            future.set_result(result)
        except BaseException as exc:  # noqa: BLE001 - forwarded to callers
            self._serve_error = exc
            if not self._ready.is_set():
                self._startup_error = exc
                self._ready.set()
            while True:
                try:
                    fn, future = queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if fn is not None and not future.done():
                    future.set_exception(exc)
            raise

    def _ensure_started(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._startup_error = None
            self._serve_error = None
            self._ready = threading.Event()
            self._loop = asyncio.new_event_loop()
            self._queue = asyncio.Queue()
            self._thread = threading.Thread(
                target=self._thread_main,
                name="mcp-tool-client",
                daemon=True,
            )
            self._thread.start()
        if not self._ready.wait(timeout=self._connect_timeout):
            raise TimeoutError("timed out connecting to MCP server")
        if self._startup_error is not None:
            raise RuntimeError(
                f"failed to connect to MCP server: {self._startup_error}"
            ) from self._startup_error

    def _request(self, fn, timeout: float | None = None):
        self._ensure_started()
        if self._serve_error is not None:
            raise RuntimeError(
                f"MCP client session failed: {self._serve_error}"
            ) from self._serve_error
        loop = self._loop
        queue = self._queue
        if loop is None or queue is None:
            raise RuntimeError("MCP client is not connected")
        future: concurrent.futures.Future = concurrent.futures.Future()
        loop.call_soon_threadsafe(queue.put_nowait, (fn, future))
        try:
            return future.result(timeout=timeout or self._call_timeout)
        except concurrent.futures.TimeoutError as exc:
            raise TimeoutError("timed out waiting for MCP server response") from exc

    def list_tools(self) -> list[str]:
        """Return the names of the tools exposed by the MCP server."""

        async def _list(client: Client) -> list[str]:
            result = await client.list_tools()
            return [tool.name for tool in result.tools]

        return self._request(_list)

    def call_tool(self, name: str, arguments: dict) -> str:
        """Call an MCP tool and return its text output."""

        async def _call(client: Client) -> str:
            result = await client.call_tool(name, dict(arguments or {}))
            texts: list[str] = []
            for block in getattr(result, "content", []) or []:
                text = getattr(block, "text", None)
                if text is not None:
                    texts.append(str(text))
            output = "\n".join(texts)
            if getattr(result, "is_error", False) and not output.startswith("error:"):
                output = f"error: {output}" if output else "error: tool call failed"
            return output

        return self._request(_call)

    def close(self) -> None:
        """Close the MCP session and stop the background event loop."""
        with self._lock:
            thread = self._thread
            loop = self._loop
            queue = self._queue
            self._thread = None
            self._loop = None
            self._queue = None
            self._client = None
        if thread is None or loop is None or queue is None:
            return
        if thread.is_alive() and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(
                    queue.put_nowait, (None, concurrent.futures.Future())
                )
            except RuntimeError:
                pass
            thread.join(timeout=10.0)
            if thread.is_alive() and not loop.is_closed():
                try:
                    loop.call_soon_threadsafe(loop.stop)
                except RuntimeError:
                    pass
                thread.join(timeout=5.0)

    def __enter__(self) -> "MCPToolClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the StoryDesk MCP server or print its tools."
    )
    parser.add_argument(
        "--stdio",
        action="store_true",
        help="Serve MCP over stdio instead of printing the tool list.",
    )
    parser.add_argument("--corpus-dir", default="data/phase7/corpus")
    parser.add_argument("--corpus-source", default="data/cleaned/val.txt")
    parser.add_argument("--max-docs", type=int, default=40)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        server = build_server(
            corpus_dir=args.corpus_dir,
            corpus_source=args.corpus_source,
            max_docs=args.max_docs,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.stdio:
        server.run("stdio")
        return 0
    tools = asyncio.run(server.list_tools())
    for tool in tools:
        print(tool.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
