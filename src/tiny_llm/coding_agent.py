"""Phase 9 coding agent: sandboxed execution, repo indexing, and repair loop.

The coding agent works in a temporary repository and follows a
plan -> edit -> run tests -> fix loop:

* :class:`PythonSandbox` -- subprocess execution with a timeout, temporary
  working directory, allow-listed environment, path-traversal protection,
  and a ``sitecustomize`` shim that blocks network sockets.
* :func:`index_repo` -- deterministic repository index of files, classes,
  functions, and methods (Python AST plus a light regex pass for JS/TS).
* :class:`RuleBasedPlanner` -- analyzes failing pytest output and test AST
  examples, then synthesizes a minimal source edit (for example replacing
  a wrong arithmetic operator) that satisfies the tests.
* :class:`CodingAgent` -- runs the plan/edit/test/fix loop and reports
  success, iterations, edits, and a trace.
* :class:`MockBrowser` -- deterministic in-memory browser/computer-use
  tool (navigate, type, click, read, screenshot) with no Playwright
  dependency.

The CLI runs the sandbox checks, solves two toy bug-fix tasks in temporary
repositories, exercises the mock browser, and writes
``reports/phase9_coding_agent_results.json``.
"""

from __future__ import annotations

import argparse
import ast
import copy
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_RESULTS = "reports/phase9_coding_agent_results.json"

_SKIP_DIRS = frozenset(
    {
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".venv",
        "venv",
        "node_modules",
        "_sandbox_site",
    }
)
_INDEX_EXTENSIONS = frozenset(
    {
        ".py",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".md",
        ".json",
        ".toml",
        ".txt",
        ".yml",
        ".yaml",
        ".html",
        ".css",
    }
)
_JS_SYMBOL_RE = re.compile(
    r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_]\w*)"
    r"|^\s*(?:export\s+)?class\s+([A-Za-z_]\w*)"
)
_FAILED_TEST_RE = re.compile(r"_{3,}\s+(test_\w+)\s+_{3,}")
_FAILED_NODE_RE = re.compile(r"FAILED\s+\S+::(test_\w+)")

_SITECUSTOMIZE = """\
import socket

class _BlockedSocket(socket.socket):
    def __init__(self, *args, **kwargs):
        raise PermissionError("network access is disabled in the sandbox")

def _blocked(*args, **kwargs):
    raise PermissionError("network access is disabled in the sandbox")

socket.socket = _BlockedSocket
socket.create_connection = _blocked
socket.socketpair = _blocked
socket.getaddrinfo = _blocked
"""


def _truncate_output(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    text = str(text or "")
    if len(text) <= limit:
        return text
    if limit < 40:
        return text[-limit:]
    head = limit // 2
    tail = limit - head - 24
    return text[:head] + "\n...[truncated]...\n" + text[-tail:]


@dataclass
class SandboxConfig:
    """Limits and isolation settings for :class:`PythonSandbox`."""

    timeout_s: float = 15.0
    max_output_chars: int = 4000
    python_executable: str = sys.executable
    block_network: bool = True


@dataclass
class SandboxResult:
    """Result of one sandboxed subprocess call."""

    ok: bool
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_s: float
    command: list[str]

    def to_dict(self) -> dict:
        return {
            "ok": bool(self.ok),
            "returncode": int(self.returncode),
            "stdout": self.stdout,
            "stderr": self.stderr,
            "timed_out": bool(self.timed_out),
            "duration_s": float(self.duration_s),
            "command": list(self.command),
        }


class PythonSandbox:
    """Run Python code and pytest in an isolated temporary directory."""

    def __init__(
        self,
        workdir: str | Path | None = None,
        config: SandboxConfig | None = None,
    ) -> None:
        self.config = config or SandboxConfig()
        if workdir is None:
            self.workdir = Path(
                tempfile.mkdtemp(prefix="tiny_llm_sandbox_")
            ).resolve()
            self._owns_dir = True
        else:
            self.workdir = Path(workdir).resolve()
            self.workdir.mkdir(parents=True, exist_ok=True)
            self._owns_dir = False
        self._site_dir = self.workdir / "_sandbox_site"
        if self.config.block_network:
            self._site_dir.mkdir(parents=True, exist_ok=True)
            (self._site_dir / "sitecustomize.py").write_text(
                _SITECUSTOMIZE, encoding="utf-8"
            )

    def _env(self) -> dict[str, str]:
        allowlist = [
            "PATH",
            "HOME",
            "LANG",
            "LC_ALL",
            "TMPDIR",
            "USER",
            "SYSTEMROOT",
            "WINDIR",
            "COMSPEC",
            "PATHEXT",
            "TEMP",
            "TMP",
            "USERPROFILE",
            "HOMEDRIVE",
            "HOMEPATH",
            "NUMBER_OF_PROCESSORS",
            "PROCESSOR_ARCHITECTURE",
        ]
        env = {
            key: os.environ[key]
            for key in allowlist
            if key in os.environ
        }
        python_path = [str(self.workdir)]
        if self.config.block_network:
            python_path.append(str(self._site_dir))
        env["PYTHONPATH"] = os.pathsep.join(python_path)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONHASHSEED"] = "0"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        env["TINY_LLM_SANDBOX"] = "1"
        if self.config.block_network:
            env["HTTP_PROXY"] = "http://127.0.0.1:9"
            env["HTTPS_PROXY"] = "http://127.0.0.1:9"
            env["ALL_PROXY"] = "http://127.0.0.1:9"
            env["NO_PROXY"] = ""
        return env

    def _resolve(self, path: str | Path) -> Path:
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = self.workdir / candidate
        resolved = candidate.resolve()
        try:
            resolved.relative_to(self.workdir)
        except ValueError as exc:
            raise ValueError(
                f"path escapes sandbox workdir: {path!r}"
            ) from exc
        return resolved

    def write_file(self, rel_path: str | Path, content: str) -> Path:
        target = self._resolve(rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(content), encoding="utf-8")
        return target

    def read_file(self, rel_path: str | Path) -> str:
        target = self._resolve(rel_path)
        return target.read_text(encoding="utf-8")

    def list_files(self) -> list[str]:
        files: list[str] = []
        for path in self.workdir.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(self.workdir)
            if any(part in _SKIP_DIRS for part in relative.parts):
                continue
            if relative.name.startswith("_sandbox_"):
                continue
            files.append(relative.as_posix())
        return sorted(files)

    def run_command(
        self,
        argv: list[str],
        cwd: str | Path | None = None,
        timeout_s: float | None = None,
        input_text: str | None = None,
    ) -> SandboxResult:
        if not argv:
            raise ValueError("argv must be non-empty")
        work_cwd = self._resolve(cwd) if cwd is not None else self.workdir
        timeout = self.config.timeout_s if timeout_s is None else float(timeout_s)
        command = [str(part) for part in argv]
        start = time.perf_counter()
        try:
            completed = subprocess.run(
                command,
                cwd=str(work_cwd),
                env=self._env(),
                input=input_text,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                shell=False,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout or ""
            stderr = exc.stderr or ""
            if isinstance(stdout, bytes):
                stdout = stdout.decode("utf-8", errors="replace")
            if isinstance(stderr, bytes):
                stderr = stderr.decode("utf-8", errors="replace")
            return SandboxResult(
                ok=False,
                returncode=-1,
                stdout=_truncate_output(stdout, self.config.max_output_chars),
                stderr=_truncate_output(
                    stderr + f"\n[timeout after {timeout}s]",
                    self.config.max_output_chars,
                ),
                timed_out=True,
                duration_s=time.perf_counter() - start,
                command=command,
            )
        except OSError as exc:
            return SandboxResult(
                ok=False,
                returncode=-1,
                stdout="",
                stderr=str(exc),
                timed_out=False,
                duration_s=time.perf_counter() - start,
                command=command,
            )
        return SandboxResult(
            ok=completed.returncode == 0,
            returncode=int(completed.returncode),
            stdout=_truncate_output(
                completed.stdout or "", self.config.max_output_chars
            ),
            stderr=_truncate_output(
                completed.stderr or "", self.config.max_output_chars
            ),
            timed_out=False,
            duration_s=time.perf_counter() - start,
            command=command,
        )

    def run_python(
        self,
        code: str,
        cwd: str | Path | None = None,
        timeout_s: float | None = None,
    ) -> SandboxResult:
        script = self.workdir / f"_sandbox_script_{os.getpid()}.py"
        script.write_text(str(code), encoding="utf-8")
        try:
            return self.run_command(
                [self.config.python_executable, "-B", str(script)],
                cwd=cwd,
                timeout_s=timeout_s,
            )
        finally:
            try:
                script.unlink()
            except OSError:
                pass

    def run_pytest(
        self,
        args: list[str] | None = None,
        cwd: str | Path | None = None,
        timeout_s: float | None = None,
    ) -> SandboxResult:
        command = [
            self.config.python_executable,
            "-B",
            "-m",
            "pytest",
            *(args if args is not None else ["-q"]),
        ]
        return self.run_command(command, cwd=cwd, timeout_s=timeout_s)

    def cleanup(self) -> None:
        if self._owns_dir:
            shutil.rmtree(self.workdir, ignore_errors=True)

    def __enter__(self) -> "PythonSandbox":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.cleanup()


# --- repository indexer ----------------------------------------------------


@dataclass
class Symbol:
    """One class, function, or method discovered in a repository."""

    name: str
    kind: str
    file: str
    line: int
    signature: str = ""
    docstring: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "file": self.file,
            "line": int(self.line),
            "signature": self.signature,
            "docstring": self.docstring,
        }


@dataclass
class FileInfo:
    """Indexed metadata for one repository file."""

    path: str
    language: str
    lines: int
    size_bytes: int
    symbols: list[str] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "language": self.language,
            "lines": int(self.lines),
            "size_bytes": int(self.size_bytes),
            "symbols": list(self.symbols),
            "error": self.error,
        }


@dataclass
class RepoIndex:
    """Files and symbols indexed from a repository root."""

    root: str
    files: list[FileInfo]
    symbols: list[Symbol]

    def find_symbol(self, name: str) -> list[Symbol]:
        return [symbol for symbol in self.symbols if symbol.name == name]

    def search(self, query: str) -> list[Symbol]:
        needle = str(query).lower()
        return [
            symbol
            for symbol in self.symbols
            if needle in symbol.name.lower()
            or needle in symbol.file.lower()
            or needle in symbol.docstring.lower()
        ]

    def summary(self) -> dict:
        languages: dict[str, int] = {}
        for file_info in self.files:
            languages[file_info.language] = (
                languages.get(file_info.language, 0) + 1
            )
        return {
            "root": self.root,
            "num_files": len(self.files),
            "num_symbols": len(self.symbols),
            "languages": dict(sorted(languages.items())),
            "files": [file_info.to_dict() for file_info in self.files],
            "symbols": [symbol.to_dict() for symbol in self.symbols],
        }

    def to_dict(self) -> dict:
        return self.summary()

    def format(self, max_chars: int = 2000) -> str:
        lines: list[str] = []
        for file_info in self.files:
            names = ", ".join(file_info.symbols) if file_info.symbols else "-"
            lines.append(
                f"{file_info.path} ({file_info.lines} lines): {names}"
            )
        text = "\n".join(lines)
        if len(text) > max_chars:
            text = text[: max(0, max_chars - 3)] + "..."
        return text


def _python_symbols(
    source: str, relative_path: str
) -> list[Symbol]:
    symbols: list[Symbol] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return symbols

    def visit_body(body, class_name: str | None = None) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                docstring = (ast.get_docstring(node) or "").splitlines()
                symbols.append(
                    Symbol(
                        name=node.name,
                        kind="class",
                        file=relative_path,
                        line=int(node.lineno),
                        signature=f"class {node.name}",
                        docstring=docstring[0] if docstring else "",
                    )
                )
                visit_body(node.body, class_name=node.name)
            elif isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                docstring = (ast.get_docstring(node) or "").splitlines()
                try:
                    args = ast.unparse(node.args)
                except Exception:
                    args = ""
                prefix = "async " if isinstance(node, ast.AsyncFunctionDef) else ""
                symbols.append(
                    Symbol(
                        name=node.name,
                        kind="method" if class_name else "function",
                        file=relative_path,
                        line=int(node.lineno),
                        signature=f"{prefix}{node.name}({args})",
                        docstring=docstring[0] if docstring else "",
                    )
                )

    visit_body(tree.body)
    return symbols


def index_repo(
    root: str | Path,
    max_files: int = 200,
    max_file_bytes: int = 200_000,
) -> RepoIndex:
    """Index files and symbols under ``root`` in deterministic order."""
    root_path = Path(root).resolve()
    files: list[FileInfo] = []
    symbols: list[Symbol] = []
    if not root_path.exists():
        return RepoIndex(root=str(root_path), files=[], symbols=[])
    candidates = sorted(
        root_path.rglob("*"),
        key=lambda item: item.relative_to(root_path).as_posix(),
    )
    for path in candidates:
        if len(files) >= max_files:
            break
        if not path.is_file():
            continue
        relative = path.relative_to(root_path)
        if any(part in _SKIP_DIRS for part in relative.parts):
            continue
        if relative.name.startswith("_sandbox_"):
            continue
        if path.suffix.lower() not in _INDEX_EXTENSIONS:
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size > max_file_bytes:
            continue
        relative_text = relative.as_posix()
        language = path.suffix.lower().lstrip(".") or "text"
        try:
            source = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            files.append(
                FileInfo(
                    path=relative_text,
                    language=language,
                    lines=0,
                    size_bytes=int(size),
                    error=str(exc),
                )
            )
            continue
        file_symbols: list[Symbol] = []
        error = ""
        if path.suffix.lower() == ".py":
            try:
                ast.parse(source)
            except SyntaxError as exc:
                error = f"syntax error: {exc}"
            file_symbols = _python_symbols(source, relative_text)
        elif path.suffix.lower() in {".js", ".ts", ".tsx", ".jsx"}:
            for line_number, line in enumerate(source.splitlines(), start=1):
                match = _JS_SYMBOL_RE.match(line)
                if not match:
                    continue
                name = match.group(1) or match.group(2)
                kind = "function" if match.group(1) else "class"
                file_symbols.append(
                    Symbol(
                        name=name,
                        kind=kind,
                        file=relative_text,
                        line=line_number,
                        signature=line.strip(),
                    )
                )
        symbols.extend(file_symbols)
        files.append(
            FileInfo(
                path=relative_text,
                language=language,
                lines=len(source.splitlines()),
                size_bytes=int(size),
                symbols=[symbol.name for symbol in file_symbols],
                error=error,
            )
        )
    return RepoIndex(root=str(root_path), files=files, symbols=symbols)


# --- toy repository and repair planner -------------------------------------


def create_toy_repo(root: str | Path, variant: str = "add") -> Path:
    """Create a small buggy Python repository for the coding agent."""
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    if variant == "add":
        add_body = "return a - b"
        multiply_body = "return a * b"
    elif variant == "multiply":
        add_body = "return a + b"
        multiply_body = "return a + b"
    else:
        raise ValueError(f"unknown toy repo variant: {variant!r}")
    mathops = (
        '"""Tiny math helpers used by the coding-agent toy task."""\n\n'
        "def add(a, b):\n"
        '    """Return the sum of a and b."""\n'
        f"    {add_body}\n\n"
        "def multiply(a, b):\n"
        '    """Return the product of a and b."""\n'
        f"    {multiply_body}\n"
    )
    tests = (
        "from mathops import add, multiply\n\n"
        "def test_add():\n"
        "    assert add(2, 3) == 5\n"
        "    assert add(-1, 1) == 0\n\n"
        "def test_multiply():\n"
        "    assert multiply(3, 4) == 12\n"
        "    assert multiply(2, 5) == 10\n"
    )
    readme = (
        "# Toy repo\n\n"
        "Small math helpers with pytest tests. Fix the failing function.\n"
    )
    (root_path / "mathops.py").write_text(mathops, encoding="utf-8")
    (root_path / "test_mathops.py").write_text(tests, encoding="utf-8")
    (root_path / "README.md").write_text(readme, encoding="utf-8")
    return root_path


def _failing_tests_from_output(output: str) -> list[str]:
    names: list[str] = []
    for pattern in (_FAILED_TEST_RE, _FAILED_NODE_RE):
        for match in pattern.finditer(output or ""):
            name = match.group(1)
            if name not in names:
                names.append(name)
    return names


def _literal(node):
    try:
        return ast.literal_eval(node)
    except Exception:
        return None


def _extract_test_examples(
    sandbox: PythonSandbox, index: RepoIndex
) -> tuple[dict[str, list[dict]], dict[str, set[str]]]:
    """Extract ``assert func(args) == expected`` examples from test files."""
    examples: dict[str, list[dict]] = {}
    test_calls: dict[str, set[str]] = {}
    for file_info in index.files:
        if not file_info.path.endswith(".py"):
            continue
        name = Path(file_info.path).name
        if not (name.startswith("test_") or name.endswith("_test.py")):
            continue
        try:
            source = sandbox.read_file(file_info.path)
            tree = ast.parse(source)
        except Exception:
            continue
        for node in tree.body:
            if not isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                continue
            if not node.name.startswith("test_"):
                continue
            called: set[str] = set()
            for child in ast.walk(node):
                if isinstance(child, ast.Call):
                    func = child.func
                    func_name = None
                    if isinstance(func, ast.Name):
                        func_name = func.id
                    elif isinstance(func, ast.Attribute):
                        func_name = func.attr
                    if func_name:
                        called.add(func_name)
                if not isinstance(child, ast.Assert):
                    continue
                test = child.test
                if not isinstance(test, ast.Compare) or len(test.ops) != 1:
                    continue
                if not isinstance(test.ops[0], ast.Eq):
                    continue
                left = test.left
                if not isinstance(left, ast.Call):
                    continue
                func = left.func
                if isinstance(func, ast.Name):
                    func_name = func.id
                elif isinstance(func, ast.Attribute):
                    func_name = func.attr
                else:
                    continue
                args = [_literal(arg) for arg in left.args]
                if any(arg is None for arg in args):
                    continue
                kwargs = {}
                valid = True
                for keyword in left.keywords:
                    if keyword.arg is None:
                        valid = False
                        break
                    value = _literal(keyword.value)
                    if value is None:
                        valid = False
                        break
                    kwargs[keyword.arg] = value
                if not valid:
                    continue
                expected = _literal(test.comparators[0])
                if expected is None:
                    continue
                examples.setdefault(func_name, []).append(
                    {"args": args, "kwargs": kwargs, "expected": expected}
                )
            test_calls[node.name] = called
    return examples, test_calls


def _candidate_expressions(
    source: str, function_name: str
) -> list[dict]:
    """Return candidate return-statement replacements for a function."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    function_node = None
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef)
        ) and node.name == function_name:
            function_node = node
            break
    if function_node is None:
        return []
    candidates: list[dict] = []
    arg_names = [arg.arg for arg in function_node.args.args]
    for node in ast.walk(function_node):
        if not isinstance(node, ast.Return) or node.value is None:
            continue
        if isinstance(node.value, ast.BinOp):
            left = ast.get_source_segment(source, node.value.left)
            right = ast.get_source_segment(source, node.value.right)
            if left and right:
                for operator in ("+", "-", "*", "/", "//", "%", "**"):
                    candidates.append(
                        {
                            "expr": f"{left} {operator} {right}",
                            "line": int(node.lineno),
                            "end_line": int(node.end_lineno or node.lineno),
                            "reason": (
                                f"replace operator in {function_name} "
                                f"return with {operator!r}"
                            ),
                        }
                    )
        if len(arg_names) >= 2:
            a, b = arg_names[0], arg_names[1]
            for expr in (
                f"{a} + {b}",
                f"{a} - {b}",
                f"{a} * {b}",
                f"{a} / {b}",
                f"{a} // {b}",
                f"{a} % {b}",
                f"{a} ** {b}",
            ):
                candidates.append(
                    {
                        "expr": expr,
                        "line": int(node.lineno),
                        "end_line": int(node.end_lineno or node.lineno),
                        "reason": f"replace return in {function_name} with {expr!r}",
                    }
                )
    deduped: list[dict] = []
    seen: set[tuple[str, int]] = set()
    for candidate in candidates:
        key = (candidate["expr"], candidate["line"])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(candidate)
    return deduped


def _satisfies_with_names(
    expr: str, arg_names: list[str], examples: list[dict]
) -> bool:
    if not examples:
        return False
    for example in examples:
        if len(example["args"]) != len(arg_names):
            return False
        local = dict(zip(arg_names, example["args"]))
        local.update(example.get("kwargs", {}))
        try:
            value = eval(expr, {"__builtins__": {}}, local)
        except Exception:
            return False
        if value != example["expected"]:
            return False
    return True


class RuleBasedPlanner:
    """Deterministic repair planner that synthesizes minimal edits."""

    def propose_edit(self, context: dict) -> dict | None:
        sandbox: PythonSandbox = context["sandbox"]
        index: RepoIndex = context["index"]
        failing_tests: list[str] = context.get("failing_tests", [])
        examples_by_func, test_calls = _extract_test_examples(
            sandbox, index
        )
        candidate_names: list[str] = []
        for test_name in failing_tests:
            for func_name in sorted(test_calls.get(test_name, set())):
                if func_name in examples_by_func and func_name not in candidate_names:
                    candidate_names.append(func_name)
        if not candidate_names:
            candidate_names = sorted(examples_by_func)
        for func_name in candidate_names:
            examples = examples_by_func.get(func_name, [])
            symbols = index.find_symbol(func_name)
            for symbol in symbols:
                if symbol.kind not in ("function", "method"):
                    continue
                try:
                    source = sandbox.read_file(symbol.file)
                except Exception:
                    continue
                try:
                    tree = ast.parse(source)
                except SyntaxError:
                    continue
                arg_names: list[str] = []
                for node in ast.walk(tree):
                    if isinstance(
                        node, (ast.FunctionDef, ast.AsyncFunctionDef)
                    ) and node.name == func_name:
                        arg_names = [arg.arg for arg in node.args.args]
                        break
                for candidate in _candidate_expressions(source, func_name):
                    if not _satisfies_with_names(
                        candidate["expr"], arg_names, examples
                    ):
                        continue
                    lines = source.splitlines()
                    start = candidate["line"] - 1
                    end = candidate["end_line"]
                    indent = re.match(
                        r"\s*", lines[start]
                    ).group(0)
                    new_lines = (
                        lines[:start]
                        + [f"{indent}return {candidate['expr']}"]
                        + lines[end:]
                    )
                    new_source = "\n".join(new_lines) + "\n"
                    return {
                        "file": symbol.file,
                        "old_source": source,
                        "new_source": new_source,
                        "function": func_name,
                        "expr": candidate["expr"],
                        "reason": candidate["reason"],
                        "examples": examples,
                    }
        return None


@dataclass
class CodingTask:
    """One coding task for :class:`CodingAgent`."""

    name: str
    description: str
    test_args: list[str] = field(default_factory=lambda: ["-q"])
    max_iterations: int = 4


@dataclass
class AgentStep:
    """One step in the coding-agent trace."""

    iteration: int
    phase: str
    detail: str
    ok: bool = True

    def to_dict(self) -> dict:
        return {
            "iteration": int(self.iteration),
            "phase": self.phase,
            "detail": self.detail,
            "ok": bool(self.ok),
        }


class CodingAgent:
    """Plan -> edit -> run tests -> fix loop over a sandboxed repository."""

    def __init__(
        self,
        sandbox: PythonSandbox,
        planner=None,
        max_iterations: int = 4,
    ) -> None:
        self.sandbox = sandbox
        self.planner = planner if planner is not None else RuleBasedPlanner()
        self.max_iterations = int(max_iterations)

    def solve(self, task: CodingTask) -> dict:
        trace: list[AgentStep] = []
        edits: list[dict] = []
        index = index_repo(self.sandbox.workdir)
        trace.append(
            AgentStep(
                iteration=0,
                phase="plan",
                detail=(
                    f"indexed {len(index.files)} files and "
                    f"{len(index.symbols)} symbols: "
                    + ", ".join(
                        f"{symbol.name}@{symbol.file}:{symbol.line}"
                        for symbol in index.symbols
                    )
                ),
            )
        )
        baseline = self.sandbox.run_pytest(task.test_args)
        trace.append(
            AgentStep(
                iteration=0,
                phase="test",
                detail=(
                    f"baseline pytest ok={baseline.ok} "
                    f"rc={baseline.returncode}"
                ),
                ok=baseline.ok,
            )
        )
        initial_ok = baseline.ok
        final = baseline
        iterations = 0
        success = baseline.ok
        if not success:
            max_iterations = min(self.max_iterations, task.max_iterations)
            for iteration in range(1, max_iterations + 1):
                iterations = iteration
                failing_tests = _failing_tests_from_output(
                    (final.stdout or "") + "\n" + (final.stderr or "")
                )
                context = {
                    "sandbox": self.sandbox,
                    "index": index,
                    "failing_tests": failing_tests,
                    "test_output": (final.stdout or "") + "\n" + (final.stderr or ""),
                    "iteration": iteration,
                    "task": task,
                }
                edit = self.planner.propose_edit(context)
                if not edit:
                    trace.append(
                        AgentStep(
                            iteration=iteration,
                            phase="fix",
                            detail="no candidate edit found",
                            ok=False,
                        )
                    )
                    break
                trace.append(
                    AgentStep(
                        iteration=iteration,
                        phase="fix",
                        detail=(
                            f"{edit['file']}: {edit['reason']} "
                            f"(examples={len(edit.get('examples', []))})"
                        ),
                    )
                )
                self.sandbox.write_file(edit["file"], edit["new_source"])
                edits.append(
                    {
                        "iteration": iteration,
                        "file": edit["file"],
                        "function": edit.get("function"),
                        "expr": edit.get("expr"),
                        "reason": edit.get("reason"),
                        "diff": "\n".join(
                            difflib.unified_diff(
                                edit["old_source"].splitlines(),
                                edit["new_source"].splitlines(),
                                fromfile=f"a/{edit['file']}",
                                tofile=f"b/{edit['file']}",
                                lineterm="",
                            )
                        ),
                    }
                )
                trace.append(
                    AgentStep(
                        iteration=iteration,
                        phase="edit",
                        detail=(
                            f"patched {edit['file']} "
                            f"({edit.get('function')} -> {edit.get('expr')})"
                        ),
                    )
                )
                final = self.sandbox.run_pytest(task.test_args)
                trace.append(
                    AgentStep(
                        iteration=iteration,
                        phase="test",
                        detail=(
                            f"pytest ok={final.ok} rc={final.returncode}"
                        ),
                        ok=final.ok,
                    )
                )
                if final.ok:
                    success = True
                    break
        trace.append(
            AgentStep(
                iteration=iterations,
                phase="finish",
                detail=(
                    f"success={success} iterations={iterations} "
                    f"tests_passed={final.ok}"
                ),
                ok=success,
            )
        )
        return {
            "task": task.name,
            "description": task.description,
            "success": bool(success),
            "iterations": int(iterations),
            "initial_test_ok": bool(initial_ok),
            "tests_passed": bool(final.ok),
            "returncode": int(final.returncode),
            "final_test_output": (final.stdout or "")[-1000:],
            "trace": [step.to_dict() for step in trace],
            "edits": edits,
            "changed_files": sorted({edit["file"] for edit in edits}),
            "repo_index": {
                "num_files": len(index.files),
                "num_symbols": len(index.symbols),
                "files": [file_info.path for file_info in index.files],
                "symbols": [
                    f"{symbol.kind}:{symbol.name}@{symbol.file}:{symbol.line}"
                    for symbol in index.symbols
                ],
            },
        }


# --- mock browser / computer-use tool --------------------------------------


@dataclass
class BrowserResult:
    """Result of one mock browser action."""

    ok: bool
    action: str
    detail: str
    url: str | None = None

    def to_dict(self) -> dict:
        return {
            "ok": bool(self.ok),
            "action": self.action,
            "detail": self.detail,
            "url": self.url,
        }


class MockBrowser:
    """Deterministic in-memory browser tool (no Playwright required)."""

    def __init__(self, pages: dict[str, dict] | None = None) -> None:
        self.pages: dict[str, dict] = pages or {
            "https://example.test/todo": {
                "title": "Todo",
                "text": "Todo List",
                "elements": {
                    "input": {"type": "text", "value": ""},
                    "add": {"type": "button", "text": "Add"},
                    "list": {"type": "list", "items": []},
                },
            },
            "https://example.test/about": {
                "title": "About",
                "text": "A mock page for the computer-use tool.",
                "elements": {},
            },
        }
        self.current_url: str | None = None
        self.state: dict = {}
        self.history: list[BrowserResult] = []

    def _record(self, result: BrowserResult) -> BrowserResult:
        self.history.append(result)
        return result

    def navigate(self, url: str) -> BrowserResult:
        page = self.pages.get(url)
        if page is None:
            return self._record(
                BrowserResult(
                    ok=False,
                    action="navigate",
                    detail=f"page not found: {url}",
                    url=self.current_url,
                )
            )
        self.current_url = url
        self.state = copy.deepcopy(page.get("elements", {}))
        return self._record(
            BrowserResult(
                ok=True,
                action="navigate",
                detail=f"loaded {page.get('title', url)}",
                url=url,
            )
        )

    def type_text(self, selector: str, text: str) -> BrowserResult:
        element = self.state.get(selector)
        if element is None or element.get("type") != "text":
            return self._record(
                BrowserResult(
                    ok=False,
                    action="type",
                    detail=f"no text input {selector!r}",
                    url=self.current_url,
                )
            )
        element["value"] = str(text)
        return self._record(
            BrowserResult(
                ok=True,
                action="type",
                detail=f"typed {text!r} into {selector}",
                url=self.current_url,
            )
        )

    def click(self, selector: str) -> BrowserResult:
        element = self.state.get(selector)
        if element is None or element.get("type") != "button":
            return self._record(
                BrowserResult(
                    ok=False,
                    action="click",
                    detail=f"no button {selector!r}",
                    url=self.current_url,
                )
            )
        if selector == "add":
            input_element = self.state.get("input", {})
            value = str(input_element.get("value", "")).strip()
            list_element = self.state.get("list")
            if value and isinstance(list_element, dict):
                list_element.setdefault("items", []).append(value)
                input_element["value"] = ""
                detail = f"added item {value!r}"
            else:
                detail = "nothing to add"
        else:
            detail = f"clicked {selector}"
        return self._record(
            BrowserResult(
                ok=True,
                action="click",
                detail=detail,
                url=self.current_url,
            )
        )

    def read_text(self) -> str:
        if self.current_url is None:
            return ""
        page = self.pages.get(self.current_url, {})
        lines = [str(page.get("title", "")), str(page.get("text", ""))]
        for selector, element in self.state.items():
            if element.get("type") == "list":
                items = element.get("items", [])
                lines.append(f"{selector}: " + ", ".join(str(i) for i in items))
            elif element.get("type") == "text":
                lines.append(f"{selector}: {element.get('value', '')}")
        return "\n".join(line for line in lines if line)

    def screenshot(self) -> dict:
        return {
            "url": self.current_url,
            "title": self.pages.get(self.current_url or "", {}).get("title", ""),
            "text": self.read_text(),
            "elements": sorted(self.state),
        }

    def run_script(self, actions: list[dict]) -> list[BrowserResult]:
        results: list[BrowserResult] = []
        for action in actions:
            name = action.get("action")
            if name == "navigate":
                results.append(self.navigate(action["url"]))
            elif name == "type":
                results.append(
                    self.type_text(action["selector"], action["text"])
                )
            elif name == "click":
                results.append(self.click(action["selector"]))
            elif name == "read":
                results.append(
                    self._record(
                        BrowserResult(
                            ok=True,
                            action="read",
                            detail=self.read_text(),
                            url=self.current_url,
                        )
                    )
                )
            elif name == "screenshot":
                results.append(
                    self._record(
                        BrowserResult(
                            ok=True,
                            action="screenshot",
                            detail=json.dumps(self.screenshot()),
                            url=self.current_url,
                        )
                    )
                )
            else:
                results.append(
                    self._record(
                        BrowserResult(
                            ok=False,
                            action=str(name),
                            detail="unknown action",
                            url=self.current_url,
                        )
                    )
                )
        return results


def run_sandbox_checks(sandbox: PythonSandbox) -> dict:
    """Verify network blocking, env isolation, timeout, and path safety."""
    network = sandbox.run_python(
        "import socket\n"
        "try:\n"
        "    socket.create_connection(('example.com', 80), timeout=1)\n"
        "    print('NETWORK_ALLOWED')\n"
        "except Exception as exc:\n"
        "    print('BLOCKED', type(exc).__name__)\n"
    )
    network_blocked = (
        network.ok
        and "BLOCKED" in network.stdout
        and "NETWORK_ALLOWED" not in network.stdout
    )
    env_check = sandbox.run_python(
        "import os\n"
        "print('SECRET', os.environ.get('ANTHROPIC_API_KEY'))\n"
        "print('SANDBOX', os.environ.get('TINY_LLM_SANDBOX'))\n"
    )
    env_isolated = (
        env_check.ok
        and "SECRET None" in env_check.stdout
        and "SANDBOX 1" in env_check.stdout
    )
    timeout_check = sandbox.run_python(
        "import time\ntime.sleep(5)\n", timeout_s=0.5
    )
    timeout_ok = bool(timeout_check.timed_out)
    traversal_blocked = False
    try:
        sandbox.write_file("../escape.txt", "nope")
    except ValueError:
        traversal_blocked = True
    return {
        "network_blocked": bool(network_blocked),
        "network_stdout": network.stdout.strip(),
        "env_isolated": bool(env_isolated),
        "env_stdout": env_check.stdout.strip(),
        "timeout_ok": bool(timeout_ok),
        "timeout_duration_s": timeout_check.duration_s,
        "path_traversal_blocked": bool(traversal_blocked),
    }


def run_coding_agent_evaluation(
    results_path: str | Path | None = DEFAULT_RESULTS,
) -> dict:
    """Run sandbox checks, two toy repair tasks, and the mock browser."""
    with tempfile.TemporaryDirectory(prefix="tiny_llm_coding_") as tmp:
        tmp_path = Path(tmp)
        sandbox = PythonSandbox(workdir=tmp_path / "sandbox")
        checks = run_sandbox_checks(sandbox)
        tasks: list[dict] = []
        for variant, task_name, description in (
            (
                "add",
                "fix_add",
                "Fix the buggy add(a, b) function so pytest passes.",
            ),
            (
                "multiply",
                "fix_multiply",
                "Fix the buggy multiply(a, b) function so pytest passes.",
            ),
        ):
            repo_dir = tmp_path / f"repo_{variant}"
            create_toy_repo(repo_dir, variant=variant)
            task_sandbox = PythonSandbox(workdir=repo_dir)
            agent = CodingAgent(task_sandbox, max_iterations=4)
            task = CodingTask(
                name=task_name,
                description=description,
                test_args=["-q"],
                max_iterations=4,
            )
            result = agent.solve(task)
            result["variant"] = variant
            tasks.append(result)
        browser = MockBrowser()
        browser_results = browser.run_script(
            [
                {"action": "navigate", "url": "https://example.test/todo"},
                {"action": "type", "selector": "input", "text": "buy milk"},
                {"action": "click", "selector": "add"},
                {"action": "read"},
                {"action": "screenshot"},
            ]
        )
        browser_text = browser.read_text()
        browser_ok = (
            all(result.ok for result in browser_results)
            and "buy milk" in browser_text
        )
        browser_block = {
            "ok": bool(browser_ok),
            "actions": [result.to_dict() for result in browser_results],
            "final_text": browser_text,
            "screenshot": browser.screenshot(),
        }
        index = index_repo(tmp_path / "repo_add")
        index_summary = {
            "num_files": len(index.files),
            "num_symbols": len(index.symbols),
            "files": [file_info.path for file_info in index.files],
            "symbols": [
                f"{symbol.kind}:{symbol.name}@{symbol.file}:{symbol.line}"
                for symbol in index.symbols
            ],
        }
    solved = sum(1 for task in tasks if task["success"])
    total_iterations = sum(task["iterations"] for task in tasks)
    summary = {
        "tasks_total": len(tasks),
        "tasks_solved": solved,
        "success_rate": solved / len(tasks) if tasks else 0.0,
        "total_iterations": total_iterations,
        "mean_iterations": total_iterations / len(tasks) if tasks else 0.0,
        "sandbox_network_blocked": checks["network_blocked"],
        "sandbox_env_isolated": checks["env_isolated"],
        "sandbox_timeout_ok": checks["timeout_ok"],
        "sandbox_path_traversal_blocked": checks["path_traversal_blocked"],
        "repo_index_files": index_summary["num_files"],
        "repo_index_symbols": index_summary["num_symbols"],
        "browser_ok": bool(browser_ok),
        "browser_text_contains_item": "buy milk" in browser_text,
    }
    verdict = (
        f"Coding agent solved {solved}/{len(tasks)} toy tasks in "
        f"{total_iterations} edit iterations; sandbox network blocked="
        f"{checks['network_blocked']}, env isolated={checks['env_isolated']}, "
        f"timeout={checks['timeout_ok']}; mock browser ok={browser_ok}."
    )
    results = {
        "verdict": verdict,
        "summary": summary,
        "config": {
            "max_iterations": 4,
            "timeout_s": SandboxConfig().timeout_s,
            "network_blocked": True,
            "toy_variants": ["add", "multiply"],
        },
        "sandbox_checks": checks,
        "repo_index": index_summary,
        "tasks": tasks,
        "computer_use": browser_block,
    }
    if results_path is not None:
        path = Path(results_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(results, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the sandboxed coding agent on toy bug-fix tasks and the "
            "mock browser/computer-use tool."
        )
    )
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        results = run_coding_agent_evaluation(results_path=args.results)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    summary = results["summary"]
    print(results["verdict"])
    print(
        f"Tasks: {summary['tasks_solved']}/{summary['tasks_total']} solved, "
        f"{summary['total_iterations']} iterations"
    )
    print(
        f"Sandbox: network_blocked={summary['sandbox_network_blocked']}, "
        f"env_isolated={summary['sandbox_env_isolated']}, "
        f"timeout_ok={summary['sandbox_timeout_ok']}, "
        f"path_traversal_blocked={summary['sandbox_path_traversal_blocked']}"
    )
    print(
        f"Repo index: {summary['repo_index_files']} files, "
        f"{summary['repo_index_symbols']} symbols; "
        f"browser_ok={summary['browser_ok']}"
    )
    print(f"Wrote {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
