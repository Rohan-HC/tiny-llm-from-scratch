"""Tests for the Phase 10 hardened sandbox v2."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from tiny_llm import sandbox_v2 as sandbox_module
from tiny_llm.sandbox_v2 import (
    DockerDetection,
    SandboxV2,
    SandboxV2Config,
    SubprocessBackend,
    build_docker_command,
    detect_docker,
    main,
    run_isolation_checks,
    run_sandbox_v2_evaluation,
    run_task_suite,
)


def _unavailable_detection() -> DockerDetection:
    return DockerDetection(
        available=False,
        docker_path="C:/fake/docker.exe",
        server_version=None,
        blocker="failed to connect to the docker API: daemon unavailable",
        command=["docker", "info", "--format", "{{.ServerVersion}}"],
    )


def test_path_traversal_guard(tmp_path):
    sandbox = SandboxV2(workdir=tmp_path / "work")
    sandbox.write_file("src/a.py", "print('hi')\n")
    sandbox.write_file("README.md", "# hi\n")
    assert sandbox.read_file("src/a.py") == "print('hi')\n"
    assert sandbox.list_files() == ["README.md", "src/a.py"]
    with pytest.raises(ValueError):
        sandbox.write_file("../escape.txt", "nope")
    with pytest.raises(ValueError):
        sandbox.read_file("../outside.txt")
    with pytest.raises(ValueError):
        sandbox.run_command(
            [sandbox.config.python_executable, "-c", "print(1)"], cwd=".."
        )
    with pytest.raises(ValueError):
        sandbox.write_file(str(tmp_path / "absolute_escape.txt"), "nope")


def test_env_scrub_and_cwd_jail(tmp_path, monkeypatch):
    monkeypatch.setenv("TINY_LLM_SANDBOX_SENTINEL", "parent-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-secret")
    sandbox = SandboxV2(
        workdir=tmp_path / "work",
        config=SandboxV2Config(backend="subprocess"),
    )
    result = sandbox.run_python(
        "import os\n"
        "print('SENTINEL', os.environ.get('TINY_LLM_SANDBOX_SENTINEL'))\n"
        "print('SECRET', os.environ.get('ANTHROPIC_API_KEY'))\n"
        "print('SANDBOX', os.environ.get('TINY_LLM_SANDBOX_V2'))\n"
        "print('HOME', os.environ.get('HOME'))\n"
        "print('TMP', os.environ.get('TMP') or os.environ.get('TMPDIR'))\n"
        "print('CWD', os.getcwd())\n"
    )
    assert result.ok is True
    assert result.returncode == 0
    assert result.backend == "subprocess"
    assert "SENTINEL None" in result.stdout
    assert "SECRET None" in result.stdout
    assert "SANDBOX 1" in result.stdout
    lines = dict(
        line.split(" ", 1) for line in result.stdout.strip().splitlines()
    )
    workdir = sandbox.workdir.resolve()
    assert Path(lines["CWD"]).resolve().relative_to(workdir)
    assert Path(lines["HOME"]).resolve().relative_to(workdir)
    assert Path(lines["TMP"]).resolve().relative_to(workdir)
    assert result.isolation["env_scrubbed"] is True
    assert result.isolation["cwd_jailed"] is True


def test_network_blocked(tmp_path):
    sandbox = SandboxV2(
        workdir=tmp_path / "work",
        config=SandboxV2Config(backend="subprocess"),
    )
    result = sandbox.run_python(
        "import socket\n"
        "out = []\n"
        "try:\n"
        "    socket.create_connection(('example.com', 80), timeout=1)\n"
        "    out.append('CONNECT_ALLOWED')\n"
        "except Exception as exc:\n"
        "    out.append('CONNECT_BLOCKED:' + type(exc).__name__)\n"
        "try:\n"
        "    socket.getaddrinfo('example.com', 80)\n"
        "    out.append('DNS_ALLOWED')\n"
        "except Exception as exc:\n"
        "    out.append('DNS_BLOCKED:' + type(exc).__name__)\n"
        "print(' '.join(out))\n"
    )
    assert result.ok is True
    assert "CONNECT_BLOCKED" in result.stdout
    assert "DNS_BLOCKED" in result.stdout
    assert "CONNECT_ALLOWED" not in result.stdout
    assert "DNS_ALLOWED" not in result.stdout


def test_timeout_and_output_truncation(tmp_path):
    sandbox = SandboxV2(
        workdir=tmp_path / "work",
        config=SandboxV2Config(
            backend="subprocess", timeout_s=0.5, max_output_chars=80
        ),
    )
    timed = sandbox.run_python("import time\ntime.sleep(30)\n", timeout_s=0.5)
    assert timed.ok is False
    assert timed.timed_out is True
    assert timed.returncode == -1
    assert "timeout" in timed.stderr
    assert timed.duration_s < 15.0

    truncated = sandbox.run_python("print('x' * 10000)\n")
    assert truncated.ok is True
    assert len(truncated.stdout) <= 144
    assert "truncated" in truncated.stdout

    missing = sandbox.run_command(["definitely-not-a-real-command-xyz"], timeout_s=30.0)
    assert missing.ok is False
    assert missing.returncode == -1
    assert missing.stderr

    with pytest.raises(ValueError):
        sandbox.run_command([])


def test_run_python_and_pytest(tmp_path):
    sandbox = SandboxV2(
        workdir=tmp_path / "work",
        config=SandboxV2Config(backend="subprocess"),
    )
    result = sandbox.run_python("print(6 * 7)\n")
    assert result.ok is True
    assert result.stdout.strip() == "42"

    sandbox.write_file(
        "test_ok.py", "def test_ok():\n    assert 1 + 1 == 2\n"
    )
    passed = sandbox.run_pytest(["-q"])
    assert passed.ok is True
    assert "1 passed" in passed.stdout

    sandbox.write_file(
        "test_bad.py", "def test_bad():\n    assert 1 + 1 == 3\n"
    )
    failed = sandbox.run_pytest(["-q"])
    assert failed.ok is False
    assert failed.returncode == 1
    assert "test_bad" in failed.stdout


def test_run_isolation_checks_and_task_suite(tmp_path):
    sandbox = SandboxV2(
        workdir=tmp_path / "work",
        docker_detection=_unavailable_detection(),
    )
    checks = run_isolation_checks(sandbox)
    assert checks["network_blocked"] is True
    assert checks["env_scrubbed"] is True
    assert checks["cwd_jailed"] is True
    assert checks["path_traversal_blocked"] is True
    assert checks["timeout_enforced"] is True
    assert checks["output_truncated"] is True
    assert checks["docker_available"] is False
    assert checks["docker_blocked"] is True
    assert checks["docker_blocker"]
    if os.name == "posix":
        assert checks["resource_limits_supported"] is True
        assert checks["resource_limits_ok"] is True
        assert checks["memory_limit_enforced"] is True
    else:
        assert checks["resource_limits_supported"] is False
        assert checks["resource_limits_ok"] is None
        assert checks["memory_limit_enforced"] is None

    tasks = run_task_suite(sandbox)
    names = [task["name"] for task in tasks]
    assert "hello_math" in names
    assert "file_io" in names
    assert "pytest_pass" in names
    assert "network_blocked" in names
    assert "timeout_enforced" in names
    assert "env_scrubbed" in names
    assert "path_traversal_blocked" in names
    assert "output_truncated" in names
    for task in tasks:
        if task["name"] == "memory_limit" and os.name != "posix":
            assert task["passed"] is None
            assert task["skipped_reason"]
        else:
            assert task["passed"] is True, task


def test_detect_docker_available_and_unavailable():
    class _Completed:
        def __init__(self, returncode: int, stdout: str = "", stderr: str = ""):
            self.returncode = returncode
            self.stdout = stdout
            self.stderr = stderr

    calls: list[list[str]] = []

    def runner_ok(command, **kwargs):
        calls.append(list(command))
        return _Completed(0, stdout="27.0.0\n")

    available = detect_docker(
        SandboxV2Config(docker_check_timeout_s=1.0),
        runner=runner_ok,
        which=lambda name: "C:/docker/docker.exe",
    )
    assert available.available is True
    assert available.server_version == "27.0.0"
    assert available.blocker is None
    assert calls and calls[0][0].endswith("docker.exe")

    def runner_fail(command, **kwargs):
        return _Completed(1, stderr="failed to connect to the docker API")

    unavailable = detect_docker(
        SandboxV2Config(docker_check_timeout_s=1.0),
        runner=runner_fail,
        which=lambda name: "C:/docker/docker.exe",
    )
    assert unavailable.available is False
    assert "failed to connect" in unavailable.blocker

    missing = detect_docker(
        SandboxV2Config(docker_check_timeout_s=1.0),
        runner=runner_fail,
        which=lambda name: None,
    )
    assert missing.available is False
    assert "not found" in missing.blocker

    def runner_timeout(command, **kwargs):
        raise subprocess.TimeoutExpired(command, 1.0)

    timed = detect_docker(
        SandboxV2Config(docker_check_timeout_s=1.0),
        runner=runner_timeout,
        which=lambda name: "C:/docker/docker.exe",
    )
    assert timed.available is False
    assert "timed out" in timed.blocker


def test_build_docker_command_is_hardened(tmp_path):
    config = SandboxV2Config(
        docker_image="python:3.12-slim",
        docker_memory_mb=256,
        docker_cpus=0.5,
        docker_pids_limit=32,
        docker_tmpfs_mb=16,
    )
    command = build_docker_command(
        tmp_path, ["python", "-c", "print(1)"], config, docker_path="docker"
    )
    joined = " ".join(command)
    assert command[:2] == ["docker", "run"]
    assert "--rm" in command
    assert "--network none" in joined
    assert "--memory 256m" in joined
    assert "--memory-swap 256m" in joined
    assert "--cpus 0.5" in joined
    assert "--pids-limit 32" in joined
    assert "--read-only" in command
    assert "/tmp:rw,noexec,nosuid,size=16m" in joined
    assert "--cap-drop ALL" in joined
    assert "--security-opt no-new-privileges" in joined
    assert f"{tmp_path.resolve()}:/workspace:rw" in joined
    assert "-w /workspace" in joined
    assert "TINY_LLM_SANDBOX_V2=1" in joined
    assert command[-4:] == ["python:3.12-slim", "python", "-c", "print(1)"]
    with pytest.raises(ValueError):
        build_docker_command(tmp_path, [], config)


def test_docker_backend_blocked_and_auto_fallback(tmp_path):
    detection = _unavailable_detection()
    docker_sandbox = SandboxV2(
        workdir=tmp_path / "docker_work",
        config=SandboxV2Config(backend="docker"),
        docker_detection=detection,
    )
    assert docker_sandbox.backend_name == "docker"
    result = docker_sandbox.run_python("print('hi')\n")
    assert result.ok is False
    assert result.blocked is True
    assert result.blocker == detection.blocker
    assert result.backend == "docker"
    assert "--network" in result.command

    auto_sandbox = SandboxV2(
        workdir=tmp_path / "auto_work",
        config=SandboxV2Config(backend="auto"),
        docker_detection=detection,
    )
    assert auto_sandbox.backend_name == "subprocess"
    assert auto_sandbox.docker_detection.available is False
    auto_result = auto_sandbox.run_python("print('fallback')\n")
    assert auto_result.ok is True
    assert auto_result.stdout.strip() == "fallback"


def test_run_sandbox_v2_evaluation_tiny(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sandbox_module, "detect_docker", lambda config=None: _unavailable_detection()
    )
    results_path = tmp_path / "sandbox.json"
    results = run_sandbox_v2_evaluation(
        results_path=results_path,
        config=SandboxV2Config(
            backend="auto", timeout_s=30.0, max_output_chars=200
        ),
    )
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == results
    assert results["verdict"]
    assert "summary" in results
    summary = results["summary"]
    assert summary["backend_used"] == "subprocess"
    assert summary["docker_available"] is False
    assert summary["docker_blocked"] is True
    assert summary["docker_blocker"]
    assert summary["isolation_checks_passed"] == summary["isolation_checks_total"]
    assert summary["tasks_passed"] == summary["tasks_executed"]
    assert summary["task_success_rate"] == 1.0
    assert results["docker"]["blocked"] is True
    assert results["docker"]["command_preview"][0].endswith("docker.exe")
    assert results["docker"]["command_preview"][1] == "run"
    assert not results.get("blocked", False)


def test_run_sandbox_v2_evaluation_docker_blocked_top_level(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sandbox_module, "detect_docker", lambda config=None: _unavailable_detection()
    )
    results_path = tmp_path / "docker_blocked.json"
    results = run_sandbox_v2_evaluation(
        results_path=results_path,
        config=SandboxV2Config(backend="docker", timeout_s=2.0),
    )
    assert results["blocked"] is True
    assert results["blocker"] == _unavailable_detection().blocker
    assert results["verdict"].startswith("blocked:")
    assert results_path.exists()


def test_main_cli_tiny(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sandbox_module, "detect_docker", lambda config=None: _unavailable_detection()
    )
    results_path = tmp_path / "cli.json"
    code = main(
        [
            "--results", str(results_path),
            "--backend", "auto",
            "--timeout", "30",
            "--max-output-chars", "200",
        ]
    )
    assert code == 0
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded["summary"]["backend_used"] == "subprocess"
    assert loaded["summary"]["tasks_passed"] >= 8
