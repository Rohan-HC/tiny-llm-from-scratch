"""Tests for the Phase 9 coding agent, sandbox, indexer, and mock browser."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tiny_llm import coding_agent as ca
from tiny_llm.coding_agent import (
    CodingAgent,
    CodingTask,
    MockBrowser,
    PythonSandbox,
    RuleBasedPlanner,
    SandboxConfig,
    create_toy_repo,
    index_repo,
    run_coding_agent_evaluation,
    run_sandbox_checks,
)


# --- sandbox ---------------------------------------------------------------


def test_sandbox_write_read_list_and_path_traversal(tmp_path):
    sandbox = PythonSandbox(workdir=tmp_path / "work")
    sandbox.write_file("src/a.py", "print('hi')\n")
    sandbox.write_file("README.md", "# hi\n")
    assert sandbox.read_file("src/a.py") == "print('hi')\n"
    assert sandbox.list_files() == ["README.md", "src/a.py"]
    with pytest.raises(ValueError):
        sandbox.write_file("../escape.txt", "nope")
    with pytest.raises(ValueError):
        sandbox.read_file("../outside.txt")
    with pytest.raises(ValueError):
        sandbox.run_command(["python", "-c", "print(1)"], cwd="..")


def test_sandbox_run_python_env_and_network(tmp_path):
    sandbox = PythonSandbox(workdir=tmp_path / "work")
    result = sandbox.run_python(
        "import os\n"
        "print('SANDBOX', os.environ.get('TINY_LLM_SANDBOX'))\n"
        "print('SECRET', os.environ.get('ANTHROPIC_API_KEY'))\n"
        "print('PYTHONPATH', os.environ.get('PYTHONPATH'))\n"
    )
    assert result.ok is True
    assert result.returncode == 0
    assert "SANDBOX 1" in result.stdout
    assert "SECRET None" in result.stdout
    assert str(sandbox.workdir) in result.stdout
    assert result.timed_out is False

    network = sandbox.run_python(
        "import socket\n"
        "try:\n"
        "    socket.create_connection(('example.com', 80), timeout=1)\n"
        "    print('NETWORK_ALLOWED')\n"
        "except Exception as exc:\n"
        "    print('BLOCKED', type(exc).__name__)\n"
    )
    assert network.ok is True
    assert "BLOCKED" in network.stdout
    assert "NETWORK_ALLOWED" not in network.stdout


def test_sandbox_timeout_and_command_error(tmp_path):
    sandbox = PythonSandbox(
        workdir=tmp_path / "work",
        config=SandboxConfig(timeout_s=0.4, max_output_chars=200),
    )
    timed = sandbox.run_python("import time\ntime.sleep(5)\n", timeout_s=0.4)
    assert timed.ok is False
    assert timed.timed_out is True
    assert timed.returncode == -1
    assert "timeout" in timed.stderr
    assert timed.duration_s < 4.0

    missing = sandbox.run_command(["definitely-not-a-real-command-xyz"])
    assert missing.ok is False
    assert missing.returncode == -1
    assert missing.stderr

    with pytest.raises(ValueError):
        sandbox.run_command([])


def test_sandbox_output_truncation(tmp_path):
    sandbox = PythonSandbox(
        workdir=tmp_path / "work",
        config=SandboxConfig(max_output_chars=60),
    )
    result = sandbox.run_python("print('x' * 500)\n")
    assert result.ok is True
    assert len(result.stdout) <= 80
    assert "truncated" in result.stdout


def test_sandbox_run_pytest_pass_and_fail(tmp_path):
    sandbox = PythonSandbox(workdir=tmp_path / "work")
    sandbox.write_file(
        "test_ok.py", "def test_ok():\n    assert 1 + 1 == 2\n"
    )
    passed = sandbox.run_pytest(["-q"])
    assert passed.ok is True
    assert passed.returncode == 0
    assert "1 passed" in passed.stdout

    sandbox.write_file(
        "test_bad.py", "def test_bad():\n    assert 1 + 1 == 3\n"
    )
    failed = sandbox.run_pytest(["-q"])
    assert failed.ok is False
    assert failed.returncode == 1
    assert "test_bad" in failed.stdout


def test_sandbox_cleanup_owned_directory():
    sandbox = PythonSandbox()
    workdir = sandbox.workdir
    assert workdir.exists()
    sandbox.write_file("x.txt", "hello")
    sandbox.cleanup()
    assert not workdir.exists()


def test_run_sandbox_checks(tmp_path):
    sandbox = PythonSandbox(workdir=tmp_path / "work")
    checks = run_sandbox_checks(sandbox)
    assert checks["network_blocked"] is True
    assert checks["env_isolated"] is True
    assert checks["timeout_ok"] is True
    assert checks["path_traversal_blocked"] is True


# --- repository indexer ----------------------------------------------------


def test_index_repo_python_and_js(tmp_path):
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "junk.py").write_text("x = 1\n", encoding="utf-8")
    (root / "pkg" / "mathops.py").write_text(
        '"""Math helpers."""\n\n'
        "class Calculator:\n"
        '    """A tiny calculator."""\n'
        "    def add(self, a, b):\n"
        '        """Add two numbers."""\n'
        "        return a + b\n\n"
        "def multiply(a, b):\n"
        '    """Multiply two numbers."""\n'
        "    return a * b\n",
        encoding="utf-8",
    )
    (root / "app.js").write_text(
        "export function greet(name) {\n  return name;\n}\n"
        "class Widget {\n}\n",
        encoding="utf-8",
    )
    (root / "README.md").write_text("# Repo\n", encoding="utf-8")
    (root / "broken.py").write_text("def broken(:\n", encoding="utf-8")
    index = index_repo(root)
    paths = [file_info.path for file_info in index.files]
    assert paths == ["README.md", "app.js", "broken.py", "pkg/mathops.py"]
    assert all("__pycache__" not in path for path in paths)
    names = {(symbol.kind, symbol.name) for symbol in index.symbols}
    assert ("class", "Calculator") in names
    assert ("method", "add") in names
    assert ("function", "multiply") in names
    assert ("function", "greet") in names
    assert ("class", "Widget") in names
    add_symbol = index.find_symbol("add")[0]
    assert add_symbol.file == "pkg/mathops.py"
    assert add_symbol.line == 5
    assert add_symbol.docstring == "Add two numbers."
    assert index.find_symbol("missing") == []
    assert index.search("multiply")
    summary = index.summary()
    assert summary["num_files"] == 4
    assert summary["num_symbols"] == len(index.symbols)
    assert summary["languages"]["py"] == 2
    assert "pkg/mathops.py" in index.format()
    assert len(index.format(max_chars=20)) <= 20


def test_index_repo_missing_root(tmp_path):
    index = index_repo(tmp_path / "missing")
    assert index.files == []
    assert index.symbols == []
    assert index.summary()["num_files"] == 0


def test_create_toy_repo_variants(tmp_path):
    add_repo = create_toy_repo(tmp_path / "add", variant="add")
    assert "return a - b" in (add_repo / "mathops.py").read_text(encoding="utf-8")
    assert (add_repo / "test_mathops.py").exists()
    multiply_repo = create_toy_repo(tmp_path / "mul", variant="multiply")
    assert "return a + b" in (multiply_repo / "mathops.py").read_text(
        encoding="utf-8"
    )
    with pytest.raises(ValueError):
        create_toy_repo(tmp_path / "bad", variant="unknown")


# --- planner and coding agent ---------------------------------------------


def test_rule_based_planner_proposes_operator_fix(tmp_path):
    repo = create_toy_repo(tmp_path / "repo_add", variant="add")
    sandbox = PythonSandbox(workdir=repo)
    index = index_repo(repo)
    planner = RuleBasedPlanner()
    edit = planner.propose_edit(
        {
            "sandbox": sandbox,
            "index": index,
            "failing_tests": ["test_add"],
            "test_output": "",
            "iteration": 1,
        }
    )
    assert edit is not None
    assert edit["file"] == "mathops.py"
    assert edit["function"] == "add"
    assert edit["expr"] == "a + b"
    assert "return a + b" in edit["new_source"]
    assert "return a - b" not in edit["new_source"]
    sandbox.write_file(edit["file"], edit["new_source"])
    assert sandbox.run_pytest(["-q"]).ok is True


def test_rule_based_planner_multiply_variant(tmp_path):
    repo = create_toy_repo(tmp_path / "repo_mul", variant="multiply")
    sandbox = PythonSandbox(workdir=repo)
    index = index_repo(repo)
    edit = RuleBasedPlanner().propose_edit(
        {
            "sandbox": sandbox,
            "index": index,
            "failing_tests": ["test_multiply"],
            "test_output": "",
            "iteration": 1,
        }
    )
    assert edit is not None
    assert edit["function"] == "multiply"
    assert edit["expr"] == "a * b"
    sandbox.write_file(edit["file"], edit["new_source"])
    assert sandbox.run_pytest(["-q"]).ok is True


def test_coding_agent_solves_toy_task(tmp_path):
    repo = create_toy_repo(tmp_path / "repo", variant="add")
    sandbox = PythonSandbox(workdir=repo)
    agent = CodingAgent(sandbox, max_iterations=4)
    task = CodingTask(
        name="fix_add",
        description="Fix add(a, b) so pytest passes.",
        test_args=["-q"],
        max_iterations=4,
    )
    result = agent.solve(task)
    assert result["success"] is True
    assert result["iterations"] == 1
    assert result["initial_test_ok"] is False
    assert result["tests_passed"] is True
    assert result["returncode"] == 0
    assert result["changed_files"] == ["mathops.py"]
    assert len(result["edits"]) == 1
    assert result["edits"][0]["expr"] == "a + b"
    assert "return a + b" in sandbox.read_file("mathops.py")
    phases = [step["phase"] for step in result["trace"]]
    assert phases[0] == "plan"
    assert phases[-1] == "finish"
    assert "fix" in phases and "edit" in phases and "test" in phases
    assert result["repo_index"]["num_files"] == 3
    assert result["repo_index"]["num_symbols"] == 4


def test_coding_agent_already_passing(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "mathops.py").write_text(
        "def add(a, b):\n    return a + b\n", encoding="utf-8"
    )
    (repo / "test_mathops.py").write_text(
        "from mathops import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    sandbox = PythonSandbox(workdir=repo)
    agent = CodingAgent(sandbox)
    result = agent.solve(CodingTask(name="ok", description="already fixed"))
    assert result["success"] is True
    assert result["iterations"] == 0
    assert result["initial_test_ok"] is True
    assert result["edits"] == []


def test_coding_agent_no_candidate_edit(tmp_path):
    repo = create_toy_repo(tmp_path / "repo", variant="add")
    sandbox = PythonSandbox(workdir=repo)

    class _NoEditPlanner:
        def propose_edit(self, context):
            return None

    agent = CodingAgent(sandbox, planner=_NoEditPlanner(), max_iterations=2)
    result = agent.solve(CodingTask(name="stuck", description="no edit"))
    assert result["success"] is False
    assert result["iterations"] == 1
    assert result["tests_passed"] is False
    assert result["edits"] == []
    assert any(
        step["phase"] == "fix" and step["ok"] is False
        for step in result["trace"]
    )


def test_coding_agent_custom_planner(tmp_path):
    repo = create_toy_repo(tmp_path / "repo", variant="add")
    sandbox = PythonSandbox(workdir=repo)
    source = sandbox.read_file("mathops.py")
    fixed = source.replace("return a - b", "return a + b")

    class _ScriptedPlanner:
        def __init__(self):
            self.calls = 0

        def propose_edit(self, context):
            self.calls += 1
            return {
                "file": "mathops.py",
                "old_source": source,
                "new_source": fixed,
                "function": "add",
                "expr": "a + b",
                "reason": "scripted fix",
                "examples": [],
            }

    planner = _ScriptedPlanner()
    agent = CodingAgent(sandbox, planner=planner, max_iterations=2)
    result = agent.solve(CodingTask(name="scripted", description="scripted"))
    assert result["success"] is True
    assert result["iterations"] == 1
    assert planner.calls == 1
    assert result["edits"][0]["reason"] == "scripted fix"


# --- mock browser ----------------------------------------------------------


def test_mock_browser_script_and_failures():
    browser = MockBrowser()
    results = browser.run_script(
        [
            {"action": "navigate", "url": "https://example.test/todo"},
            {"action": "type", "selector": "input", "text": "buy milk"},
            {"action": "click", "selector": "add"},
            {"action": "read"},
            {"action": "screenshot"},
        ]
    )
    assert all(result.ok for result in results)
    assert "buy milk" in browser.read_text()
    assert "buy milk" in results[3].detail
    screenshot = json.loads(results[4].detail)
    assert screenshot["title"] == "Todo"
    assert "buy milk" in screenshot["text"]
    assert browser.history == results

    missing_page = browser.navigate("https://example.test/missing")
    assert missing_page.ok is False
    assert "not found" in missing_page.detail
    assert browser.type_text("nope", "x").ok is False
    assert browser.click("nope").ok is False
    assert browser.click("add").ok is True
    unknown = browser.run_script([{"action": "dance"}])
    assert unknown[0].ok is False
    assert unknown[0].detail == "unknown action"


def test_mock_browser_isolated_instances():
    first = MockBrowser()
    second = MockBrowser()
    first.navigate("https://example.test/todo")
    first.type_text("input", "first item")
    first.click("add")
    assert "first item" in first.read_text()
    second.navigate("https://example.test/todo")
    assert "first item" not in second.read_text()


# --- evaluation and CLI ----------------------------------------------------


def test_run_coding_agent_evaluation(tmp_path):
    results_path = tmp_path / "coding_results.json"
    results = run_coding_agent_evaluation(results_path=results_path)
    assert results_path.exists()
    assert set(results) >= {
        "verdict",
        "summary",
        "config",
        "sandbox_checks",
        "repo_index",
        "tasks",
        "computer_use",
    }
    summary = results["summary"]
    assert summary["tasks_total"] == 2
    assert summary["tasks_solved"] == 2
    assert summary["success_rate"] == 1.0
    assert summary["total_iterations"] == 2
    assert summary["sandbox_network_blocked"] is True
    assert summary["sandbox_env_isolated"] is True
    assert summary["sandbox_timeout_ok"] is True
    assert summary["sandbox_path_traversal_blocked"] is True
    assert summary["repo_index_files"] == 3
    assert summary["repo_index_symbols"] == 4
    assert summary["browser_ok"] is True
    assert summary["browser_text_contains_item"] is True
    assert len(results["tasks"]) == 2
    assert all(task["success"] for task in results["tasks"])
    assert results["computer_use"]["ok"] is True
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["summary"] == summary


def test_cli_main_writes_results(tmp_path, monkeypatch, capsys):
    results_path = tmp_path / "cli_coding.json"

    def fake_eval(results_path=None):
        payload = {
            "verdict": "fake coding verdict",
            "summary": {
                "tasks_solved": 2,
                "tasks_total": 2,
                "total_iterations": 2,
                "sandbox_network_blocked": True,
                "sandbox_env_isolated": True,
                "sandbox_timeout_ok": True,
                "sandbox_path_traversal_blocked": True,
                "repo_index_files": 3,
                "repo_index_symbols": 4,
                "browser_ok": True,
            },
        }
        Path(results_path).write_text(json.dumps(payload), encoding="utf-8")
        return payload

    monkeypatch.setattr(ca, "run_coding_agent_evaluation", fake_eval)
    code = ca.main(["--results", str(results_path)])
    assert code == 0
    assert results_path.exists()
    output = capsys.readouterr().out
    assert "fake coding verdict" in output
    assert "Wrote" in output


def test_build_parser_defaults():
    args = ca.build_parser().parse_args([])
    assert args.results == ca.DEFAULT_RESULTS
