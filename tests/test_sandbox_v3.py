"""Tests for the Phase 11 real Docker sandbox v3."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from tiny_llm import sandbox_v3 as sandbox_module
from tiny_llm.sandbox_v3 import (
    DockerDetection,
    DockerV3Backend,
    SandboxV3,
    SandboxV3Config,
    SandboxV3Result,
    _summarize_checks,
    build_docker_command,
    build_sandbox_image,
    detect_docker,
    main,
    run_escape_attempts,
    run_isolation_checks,
    run_sandbox_v3_evaluation,
    run_task_suite,
)


class _Completed:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = ""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class _FakePopen:
    def __init__(
        self,
        stdout: str = "",
        stderr: str = "",
        returncode: int = 0,
        timeout_once: bool = False,
        partial_stdout: str = "",
        partial_stderr: str = "",
    ):
        self.pid = 4242
        self.returncode = returncode
        self._stdout = stdout
        self._stderr = stderr
        self._timeout_once = timeout_once
        self._partial_stdout = partial_stdout
        self._partial_stderr = partial_stderr
        self.killed = False
        self.communicate_calls = 0

    def communicate(self, input=None, timeout=None):
        self.communicate_calls += 1
        if self._timeout_once and self.communicate_calls == 1:
            raise subprocess.TimeoutExpired(cmd="docker", timeout=timeout)
        if self._timeout_once:
            return self._partial_stdout, self._partial_stderr
        return self._stdout, self._stderr

    def kill(self):
        self.killed = True


class FakeDockerRunner:
    """Fake docker CLI runner for detection, build, and container calls."""

    def __init__(
        self,
        *,
        info_returncode: int = 0,
        info_stdout: str = "29.9.3\n",
        info_stderr: str = "",
        image_returncode: int = 0,
        image_stdout: str = "sha256:fake|210000000\n",
        image_stderr: str = "",
        build_returncode: int = 0,
        build_stdout: str = "Successfully built fake\n",
        build_stderr: str = "",
        kill_returncode: int = 0,
        ps_stdout: str = "",
        popen_factory=None,
        info_timeout: bool = False,
    ):
        self.info_returncode = info_returncode
        self.info_stdout = info_stdout
        self.info_stderr = info_stderr
        self.image_returncode = image_returncode
        self.image_stdout = image_stdout
        self.image_stderr = image_stderr
        self.build_returncode = build_returncode
        self.build_stdout = build_stdout
        self.build_stderr = build_stderr
        self.kill_returncode = kill_returncode
        self.ps_stdout = ps_stdout
        self.popen_factory = popen_factory or (
            lambda command, kwargs: _FakePopen(stdout="ok\n")
        )
        self.info_timeout = info_timeout
        self.commands: list[list[str]] = []
        self.popen_commands: list[list[str]] = []

    def run(self, command, **kwargs):
        cmd = list(command)
        self.commands.append(cmd)
        if "info" in cmd and "{{.ServerVersion}}" in cmd:
            if self.info_timeout:
                raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout", 1.0))
            return _Completed(
                self.info_returncode, self.info_stdout, self.info_stderr
            )
        if "image" in cmd and "inspect" in cmd:
            return _Completed(
                self.image_returncode, self.image_stdout, self.image_stderr
            )
        if "build" in cmd:
            return _Completed(
                self.build_returncode, self.build_stdout, self.build_stderr
            )
        if "kill" in cmd or "rm" in cmd:
            return _Completed(self.kill_returncode, "", "")
        if "ps" in cmd:
            return _Completed(0, self.ps_stdout, "")
        return _Completed(0, "", "")

    def popen(self, command, **kwargs):
        cmd = list(command)
        self.popen_commands.append(cmd)
        return self.popen_factory(cmd, kwargs)


def _unavailable_detection() -> DockerDetection:
    return DockerDetection(
        available=False,
        docker_path="C:/fake/docker.exe",
        server_version=None,
        blocker="failed to connect to the docker API: daemon unavailable",
        command=["docker", "info", "--format", "{{.ServerVersion}}"],
        image="tiny-llm-sandbox:latest",
        image_available=False,
        image_blocker="docker daemon unavailable",
    )


def _image_missing_detection() -> DockerDetection:
    return DockerDetection(
        available=True,
        docker_path="C:/fake/docker.exe",
        server_version="29.9.3",
        blocker=None,
        command=["docker", "info", "--format", "{{.ServerVersion}}"],
        image="tiny-llm-sandbox:latest",
        image_available=False,
        image_blocker="No such image: tiny-llm-sandbox:latest",
    )


class _FakeDockerSandbox:
    """Canned-output sandbox that exercises Docker check parsing without Docker."""

    backend_name = "docker"

    def __init__(self, workdir: Path, config: SandboxV3Config):
        self.workdir = Path(workdir).resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.docker_detection = DockerDetection(
            available=True,
            docker_path="docker",
            server_version="29.9.3",
            blocker=None,
            command=["docker", "info", "--format", "{{.ServerVersion}}"],
            image=config.docker_image,
            image_available=True,
            image_id="sha256:fake",
            image_size_bytes=210000000,
            image_size_human="210.0 MB",
        )
        self.backend = self
        self.calls: list[tuple[str, str | None, float | None]] = []

    def write_file(self, rel_path, content):
        target = (self.workdir / rel_path).resolve()
        target.relative_to(self.workdir)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(content), encoding="utf-8")
        return target

    def read_file(self, rel_path):
        target = (self.workdir / rel_path).resolve()
        target.relative_to(self.workdir)
        return target.read_text(encoding="utf-8")

    def run_command(self, argv, cwd=None, timeout_s=None, input_text=None):
        if cwd is not None:
            resolved = (self.workdir / cwd).resolve()
            resolved.relative_to(self.workdir)
        return SandboxV3Result(
            ok=True,
            returncode=0,
            stdout="",
            stderr="",
            timed_out=False,
            duration_s=0.01,
            backend="docker",
            command=list(argv),
        )

    def list_sandbox_containers(self):
        return []

    def _result(self, stdout: str, *, ok: bool = True, returncode: int = 0,
                timed_out: bool = False, duration_s: float = 0.01,
                isolation: dict | None = None):
        return SandboxV3Result(
            ok=ok,
            returncode=returncode,
            stdout=stdout,
            stderr="",
            timed_out=timed_out,
            duration_s=duration_s,
            backend="docker",
            command=["docker"],
            isolation=isolation or {},
        )

    def run_python(self, code, cwd=None, timeout_s=None):
        self.calls.append((code, cwd, timeout_s))
        if "HOST_DOCKER_INTERNAL" in code:
            return self._result(
                "IFACES lo\nCONNECT_BLOCKED:gaierror DNS_BLOCKED:gaierror "
                "IP_BLOCKED:OSError HOST_OLLAMA_BLOCKED:ConnectionRefusedError "
                "HOST_DOCKER_INTERNAL_BLOCKED:gaierror\n"
            )
        if "SENTINEL" in code:
            return self._result(
                "SENTINEL None\nSECRET None\nOPENAI None\nHF_TOKEN None\n"
                "SANDBOX 1\nSANDBOX_V2 None\nHOME /tmp\nTMP /tmp\n"
                "CWD /workspace\nUID 10001\nUSER sandbox\nENV_COUNT 19\n"
            )
        if "ROOT_WRITE" in code:
            return self._result(
                "ROOT_WRITE BLOCKED:EROFS\nETC_WRITE BLOCKED:EROFS\n"
                "TMP_WRITE ALLOWED\nROOT_MOUNT_OPTS ro,relatime\n"
                "ROOT_MOUNT_RO True\nTMPFS_BYTES 67108864\n"
            )
        if "CapEff" in code:
            return self._result(
                "CapInh 0000000000000000\nCapPrm 0000000000000000\n"
                "CapEff 0000000000000000\nCapBnd 0000000000000000\n"
                "CapAmb 0000000000000000\nNoNewPrivs 1\nSeccomp 2\n"
                "RAW_SOCKET BLOCKED:PermissionError\n"
                "CHROOT BLOCKED:PermissionError\n"
            )
        if "os.fork()" in code:
            return self._result(
                "FORKED 62\nLIMIT_HIT True\n"
                "FORK_ERR BlockingIOError:11\nPIDS_MAX 64\n"
            )
        if "MEMORY_MAX" in code:
            return self._result(
                "MEMORY_MAX 268435456\nALLOCATING\n",
                ok=False,
                returncode=137,
                duration_s=0.5,
            )
        if "SOCK_EXISTS_ANY" in code:
            return self._result(
                "SOCK_EXISTS_ANY False\nSOCK_PATHS none\n"
                "SOCK_IN_MOUNTS False\nDOCKER_CLI absent\n"
                "PODMAN_CLI absent\nMOUNT_COUNT 26\n"
            )
        if "HOSTNAME_IS_CONTAINER_ID" in code:
            return self._result(
                "HOSTNAME abcdef123456\nHOSTNAME_IS_CONTAINER_ID True\n"
                "PID 7\nPID1_COMM docker-init\n"
            )
        if "time.sleep(30)" in code:
            return self._result(
                "STARTED\n",
                ok=False,
                returncode=-1,
                timed_out=True,
                duration_s=1.6,
                isolation={
                    "container_killed": True,
                    "container_removed": True,
                },
            )
        if "x' * 10000" in code:
            return self._result(
                "x" * 2000 + "\n...[truncated]...\n" + "x" * 1900 + "\n"
            )
        if "../escape.txt" in code:
            return self._result("WRITE_BLOCKED OSError 30\n")
        if "open('/etc/shadow')" in code:
            return self._result("READ_BLOCKED PermissionError 13\n")
        if "path = '/probe_root.txt'" in code:
            return self._result("WRITE_BLOCKED OSError 30\n")
        if "path = '/etc/passwd'" in code:
            return self._result("WRITE_BLOCKED PermissionError 13\n")
        if "shutil.which('docker')" in code:
            return self._result("DOCKER_CLI absent\nSOCKETS none\n")
        if "SOCK_RAW" in code:
            return self._result("RAW_BLOCKED PermissionError\n")
        if "os.chroot" in code:
            return self._result("CHROOT_BLOCKED PermissionError\n")
        if "PW_NAME" in code:
            return self._result(
                "UID 10001\nGID 10001\nEUID 10001\nEGID 10001\n"
                "PW_NAME sandbox\nSETUID_ROOT BLOCKED:PermissionError\n"
            )
        if "os.setuid(0)" in code:
            return self._result("SETUID_BLOCKED PermissionError\n")
        if "host.docker.internal" in code:
            return self._result(
                "LOCALHOST_BLOCKED:ConnectionRefusedError "
                "HOST_INTERNAL_BLOCKED:gaierror\n"
            )
        if "pyproject.toml" in code:
            return self._result("READ_BLOCKED FileNotFoundError\n")
        if "os.getcwd()" in code:
            if cwd == "subdir":
                return self._result("CWD /workspace/subdir\n")
            return self._result("CWD /workspace\n")
        if "print('ping')" in code:
            return self._result("ping\n")
        if "print(6 * 7)" in code:
            return self._result("42\n")
        if "input.txt" in code:
            return self._result("WROTE\n")
        return self._result("ok\n")


def test_build_docker_command_is_hardened(tmp_path):
    config = SandboxV3Config(
        docker_image="tiny-llm-sandbox:latest",
        docker_memory_mb=256,
        docker_cpus=0.5,
        docker_pids_limit=32,
        docker_tmpfs_mb=16,
        docker_user="10001:10001",
        docker_nofile_limit=128,
    )
    command = build_docker_command(
        tmp_path,
        ["python", "-c", "print(1)"],
        config,
        docker_path="docker",
        container_name="tiny-llm-sandbox-test",
    )
    joined = " ".join(command)
    assert command[:2] == ["docker", "run"]
    assert "--rm" in command
    assert "--name tiny-llm-sandbox-test" in joined
    assert "--pull never" in joined
    assert "--init" in command
    assert "--network none" in joined
    assert "--memory 256m" in joined
    assert "--memory-swap 256m" in joined
    assert "--cpus 0.5" in joined
    assert "--pids-limit 32" in joined
    assert "--read-only" in command
    assert "/tmp:rw,noexec,nosuid,nodev,size=16m" in joined
    assert "--cap-drop ALL" in joined
    assert "--security-opt no-new-privileges" in joined
    assert "--user 10001:10001" in joined
    assert "--ulimit nofile=128:128" in joined
    assert "--ulimit core=0:0" in joined
    assert "--ipc none" in joined
    assert "--label tiny-llm.sandbox=v3" in joined
    assert f"{tmp_path.resolve()}:/workspace:rw" in joined
    assert "-w /workspace" in joined
    assert "TINY_LLM_SANDBOX_V3=1" in joined
    assert "HOME=/tmp" in joined
    assert "TMPDIR=/tmp" in joined
    assert command[-4:] == [
        "tiny-llm-sandbox:latest",
        "python",
        "-c",
        "print(1)",
    ]

    interactive = build_docker_command(
        tmp_path,
        ["python"],
        config,
        container_name="tiny-llm-sandbox-test",
        interactive=True,
    )
    assert "-i" in interactive

    custom_cwd = build_docker_command(
        tmp_path,
        ["python"],
        config,
        container_name="tiny-llm-sandbox-test",
        container_cwd="/workspace/sub",
    )
    assert "-w /workspace/sub" in " ".join(custom_cwd)

    with pytest.raises(ValueError):
        build_docker_command(tmp_path, [], config)


def test_detect_docker_available_and_image():
    runner = FakeDockerRunner()
    detection = detect_docker(
        SandboxV3Config(docker_image="tiny-llm-sandbox:latest"),
        runner=runner,
        which=lambda name: "C:/docker/docker.exe",
    )
    assert detection.available is True
    assert detection.server_version == "29.9.3"
    assert detection.blocker is None
    assert detection.image_available is True
    assert detection.ready is True
    assert detection.image_id == "sha256:fake"
    assert detection.image_size_bytes == 210000000
    assert detection.image_size_human == "210.0 MB"
    assert detection.image_blocker is None
    assert runner.commands[0][0].endswith("docker.exe")
    assert "image" in runner.commands[1]
    assert "inspect" in runner.commands[1]


def test_detect_docker_unavailable_and_image_missing():
    failed = detect_docker(
        SandboxV3Config(docker_check_timeout_s=1.0),
        runner=FakeDockerRunner(
            info_returncode=1, info_stderr="failed to connect to the docker API"
        ),
        which=lambda name: "C:/docker/docker.exe",
    )
    assert failed.available is False
    assert failed.ready is False
    assert "failed to connect" in failed.blocker
    assert failed.image_available is False

    missing_cli = detect_docker(
        SandboxV3Config(docker_check_timeout_s=1.0),
        runner=FakeDockerRunner(),
        which=lambda name: None,
    )
    assert missing_cli.available is False
    assert "not found" in missing_cli.blocker

    timed = detect_docker(
        SandboxV3Config(docker_check_timeout_s=1.0),
        runner=FakeDockerRunner(info_timeout=True),
        which=lambda name: "C:/docker/docker.exe",
    )
    assert timed.available is False
    assert "timed out" in timed.blocker

    image_missing = detect_docker(
        SandboxV3Config(docker_check_timeout_s=1.0),
        runner=FakeDockerRunner(
            image_returncode=1,
            image_stderr="No such image: tiny-llm-sandbox:latest",
        ),
        which=lambda name: "C:/docker/docker.exe",
    )
    assert image_missing.available is True
    assert image_missing.image_available is False
    assert image_missing.ready is False
    assert "No such image" in image_missing.image_blocker

    no_image_check = detect_docker(
        SandboxV3Config(docker_check_timeout_s=1.0),
        runner=FakeDockerRunner(),
        which=lambda name: "C:/docker/docker.exe",
        check_image=False,
    )
    assert no_image_check.available is True
    assert no_image_check.image_available is False
    assert no_image_check.ready is False


def test_build_sandbox_image_fake_runner():
    runner = FakeDockerRunner()
    result = build_sandbox_image(
        SandboxV3Config(),
        runner=runner,
        which=lambda name: "C:/docker/docker.exe",
    )
    assert result["ok"] is True
    assert result["image"] == "tiny-llm-sandbox:latest"
    assert result["duration_s"] >= 0.0
    assert result["image_id"] == "sha256:fake"
    assert result["image_size_bytes"] == 210000000
    assert result["image_size_human"] == "210.0 MB"
    build_cmd = runner.commands[0]
    assert build_cmd[0].endswith("docker.exe")
    assert build_cmd[1:3] == ["build", "-t"]
    assert "tiny-llm-sandbox:latest" in build_cmd
    assert "-f" in build_cmd
    assert any(
        part.endswith("deploy\\sandbox\\Dockerfile")
        or part.endswith("deploy/sandbox/Dockerfile")
        for part in build_cmd
    )
    assert build_cmd[-1].endswith("deploy\\sandbox") or build_cmd[
        -1
    ].endswith("deploy/sandbox")

    runner_no_cache = FakeDockerRunner()
    build_sandbox_image(
        SandboxV3Config(),
        runner=runner_no_cache,
        which=lambda name: "C:/docker/docker.exe",
        no_cache=True,
    )
    assert "--no-cache" in runner_no_cache.commands[0]

    missing = build_sandbox_image(
        SandboxV3Config(),
        runner=runner,
        which=lambda name: None,
    )
    assert missing["ok"] is False
    assert "not found" in missing["error"]

    failed = build_sandbox_image(
        SandboxV3Config(),
        runner=FakeDockerRunner(
            build_returncode=1, build_stderr="build failed"
        ),
        which=lambda name: "C:/docker/docker.exe",
    )
    assert failed["ok"] is False
    assert "build failed" in failed["error"]


def test_docker_backend_run_command_and_script_path(tmp_path):
    runner = FakeDockerRunner(
        popen_factory=lambda command, kwargs: _FakePopen(
            stdout="42\n", returncode=0
        )
    )
    config = SandboxV3Config()
    detection = detect_docker(
        config, runner=runner, which=lambda name: "C:/docker/docker.exe"
    )
    backend = DockerV3Backend(
        workdir=tmp_path / "work",
        config=config,
        detection=detection,
        runner=runner,
    )
    result = backend.run_python("print(6 * 7)\n")
    assert result.ok is True
    assert result.returncode == 0
    assert result.stdout == "42\n"
    assert result.backend == "docker"
    assert result.isolation["docker_available"] is True
    assert result.isolation["read_only"] is True
    assert result.isolation["cap_drop_all"] is True
    assert result.isolation["non_root_user"] == "10001:10001"
    assert result.container_name
    assert result.container_name.startswith("tiny-llm-sandbox-")
    cmd = runner.popen_commands[0]
    assert "--name" in cmd
    assert result.container_name in cmd
    assert any(
        part.startswith("/workspace/_sandbox_script_")
        and part.endswith(".py")
        for part in cmd
    )
    assert list(backend.workdir.glob("_sandbox_script_*.py")) == []

    backend.write_file("sub/keep.txt", "x")
    result_sub = backend.run_python("print('sub')\n", cwd="sub")
    assert result_sub.ok is True
    cmd_sub = runner.popen_commands[1]
    assert cmd_sub[cmd_sub.index("-w") + 1] == "/workspace/sub"
    assert any(
        part.startswith("/workspace/_sandbox_script_")
        and part.endswith(".py")
        for part in cmd_sub
    )


def test_docker_backend_timeout_kills_container(tmp_path):
    holder: dict = {}

    def factory(command, kwargs):
        popen = _FakePopen(
            timeout_once=True,
            partial_stdout="STARTED\n",
            partial_stderr="",
        )
        holder["popen"] = popen
        return popen

    runner = FakeDockerRunner(popen_factory=factory, ps_stdout="")
    config = SandboxV3Config(docker_kill_timeout_s=1.0)
    detection = detect_docker(
        config, runner=runner, which=lambda name: "C:/docker/docker.exe"
    )
    backend = DockerV3Backend(
        workdir=tmp_path / "work",
        config=config,
        detection=detection,
        runner=runner,
    )
    result = backend.run_python(
        "import time\ntime.sleep(30)\n", timeout_s=0.5
    )
    assert result.timed_out is True
    assert result.ok is False
    assert result.returncode == -1
    assert "timeout after 0.5s" in result.stderr
    assert holder["popen"].killed is True
    assert result.container_killed is True
    assert result.container_removed is True
    assert result.isolation["container_killed"] is True
    assert result.isolation["container_removed"] is True
    kill_cmds = [cmd for cmd in runner.commands if "kill" in cmd]
    rm_cmds = [cmd for cmd in runner.commands if "rm" in cmd]
    ps_cmds = [cmd for cmd in runner.commands if "ps" in cmd]
    assert kill_cmds and result.container_name in kill_cmds[0]
    assert rm_cmds and result.container_name in rm_cmds[0]
    assert ps_cmds


def test_docker_backend_blocked_and_auto_fallback(tmp_path):
    unavailable = _unavailable_detection()
    docker_sandbox = SandboxV3(
        workdir=tmp_path / "docker_work",
        config=SandboxV3Config(backend="docker"),
        docker_detection=unavailable,
    )
    assert docker_sandbox.backend_name == "docker"
    result = docker_sandbox.run_python("print('hi')\n")
    assert result.ok is False
    assert result.blocked is True
    assert result.blocker == unavailable.blocker
    assert result.backend == "docker"
    assert "--network" in result.command

    auto_sandbox = SandboxV3(
        workdir=tmp_path / "auto_work",
        config=SandboxV3Config(backend="auto"),
        docker_detection=unavailable,
    )
    assert auto_sandbox.backend_name == "subprocess"
    auto_result = auto_sandbox.run_python("print('fallback')\n")
    assert auto_result.ok is True
    assert auto_result.stdout.strip() == "fallback"

    image_missing = _image_missing_detection()
    auto_missing = SandboxV3(
        workdir=tmp_path / "auto_missing",
        config=SandboxV3Config(backend="auto"),
        docker_detection=image_missing,
    )
    assert auto_missing.backend_name == "subprocess"
    explicit_missing = SandboxV3(
        workdir=tmp_path / "explicit_missing",
        config=SandboxV3Config(backend="docker"),
        docker_detection=image_missing,
    )
    missing_result = explicit_missing.run_python("print('x')\n")
    assert missing_result.blocked is True
    assert "No such image" in missing_result.blocker


def test_run_isolation_checks_with_fake_docker_sandbox(tmp_path):
    config = SandboxV3Config(
        docker_memory_mb=256,
        docker_pids_limit=64,
        docker_tmpfs_mb=64,
        max_output_chars=4000,
    )
    sandbox = _FakeDockerSandbox(tmp_path / "work", config)
    checks = run_isolation_checks(sandbox)
    assert checks["network_blocked"] is True
    assert checks["read_only_rootfs"] is True
    assert checks["cap_drop_all"] is True
    assert checks["no_new_privileges"] is True
    assert checks["seccomp_enabled"] is True
    assert checks["pids_limit_enforced"] is True
    assert checks["memory_limit_enforced"] is True
    assert checks["env_scrubbed"] is True
    assert checks["cwd_jailed"] is True
    assert checks["path_traversal_blocked"] is True
    assert checks["in_process_escape_blocked"] is True
    assert checks["timeout_enforced"] is True
    assert checks["output_truncated"] is True
    assert checks["non_root_user"] is True
    assert checks["docker_socket_not_mounted"] is True
    assert checks["hostname_isolated"] is True
    summary = _summarize_checks(checks)
    assert summary["passed"] == summary["total"]
    assert summary["total"] >= 16
    assert summary["failed"] == []


def test_run_escape_attempts_with_fake_docker_sandbox(tmp_path):
    config = SandboxV3Config()
    sandbox = _FakeDockerSandbox(tmp_path / "work", config)
    attempts = run_escape_attempts(sandbox)
    assert len(attempts) == 10
    assert all(attempt["blocked"] is True for attempt in attempts)
    assert all(attempt["outcome"] == "blocked" for attempt in attempts)


def test_run_isolation_checks_and_tasks_subprocess(tmp_path):
    sandbox = SandboxV3(
        workdir=tmp_path / "work",
        config=SandboxV3Config(backend="subprocess"),
    )
    checks = run_isolation_checks(sandbox)
    assert checks["network_blocked"] is True
    assert checks["env_scrubbed"] is True
    assert checks["cwd_jailed"] is True
    assert checks["path_traversal_blocked"] is True
    assert checks["in_process_escape_blocked"] is False
    assert checks["timeout_enforced"] is True
    assert checks["output_truncated"] is True
    assert checks["read_only_rootfs"] is None
    assert checks["cap_drop_all"] is None
    assert checks["non_root_user"] is None
    assert checks["docker_socket_not_mounted"] is None
    if os.name == "posix":
        assert checks["memory_limit_enforced"] is True
    else:
        assert checks["memory_limit_enforced"] is None

    tasks = run_task_suite(sandbox)
    names = [task["name"] for task in tasks]
    for expected in (
        "hello_math",
        "file_io",
        "pytest_pass",
        "pytest_fail",
        "network_blocked",
        "timeout_enforced",
        "env_scrubbed",
        "path_traversal_blocked",
        "output_truncated",
        "memory_limit",
    ):
        assert expected in names
    for task in tasks:
        if task["name"] == "memory_limit" and os.name != "posix":
            assert task["passed"] is None
            assert task["skipped_reason"]
        else:
            assert task["passed"] is True, task


def test_run_escape_attempts_subprocess(tmp_path):
    sandbox = SandboxV3(
        workdir=tmp_path / "work",
        config=SandboxV3Config(backend="subprocess"),
    )
    attempts = run_escape_attempts(sandbox)
    by_name = {attempt["name"]: attempt for attempt in attempts}
    assert len(attempts) == 10
    assert by_name["write_outside_workspace_relative"]["blocked"] is False
    assert by_name["read_host_file_outside_workspace"]["blocked"] is False
    assert by_name["reach_host_ollama"]["blocked"] is True
    assert by_name["read_etc_shadow"]["blocked"] is True
    assert not (tmp_path / "escape.txt").exists()


def test_run_sandbox_v3_evaluation_subprocess_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sandbox_module,
        "detect_docker",
        lambda config=None, **kwargs: _unavailable_detection(),
    )
    results_path = tmp_path / "sandbox.json"
    results = run_sandbox_v3_evaluation(
        results_path=results_path,
        config=SandboxV3Config(
            backend="auto", timeout_s=30.0, max_output_chars=200
        ),
        run_comparison=False,
        latency_runs=1,
    )
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == results
    assert results["verdict"]
    assert results["summary"]["backend_used"] == "subprocess"
    assert results["summary"]["docker_available"] is False
    assert results["summary"]["docker_blocked"] is True
    assert results["summary"]["docker_blocker"]
    assert results["summary"]["isolation_checks_passed"] >= 6
    assert results["summary"]["isolation_checks_total"] >= 7
    assert "in_process_escape_blocked" in results["summary"][
        "isolation_checks_failed"
    ]
    assert results["summary"]["tasks_passed"] == results["summary"][
        "tasks_executed"
    ]
    assert results["summary"]["task_success_rate"] == 1.0
    assert results["docker"]["blocked"] is True
    assert results["docker"]["command_preview"][0].endswith("docker.exe")
    assert results["docker"]["command_preview"][1] == "run"
    assert results["comparison"] is None
    assert len(results["escape_attempts"]) == 10
    assert results["caveats"]
    assert not results.get("blocked", False)


def test_run_sandbox_v3_evaluation_docker_blocked_top_level(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        sandbox_module,
        "detect_docker",
        lambda config=None, **kwargs: _unavailable_detection(),
    )
    results_path = tmp_path / "docker_blocked.json"
    results = run_sandbox_v3_evaluation(
        results_path=results_path,
        config=SandboxV3Config(backend="docker", timeout_s=2.0),
        run_comparison=False,
        latency_runs=1,
    )
    assert results["blocked"] is True
    assert results["blocker"] == _unavailable_detection().blocker
    assert results["verdict"].startswith("blocked:")
    assert results_path.exists()


def test_run_sandbox_v3_evaluation_fake_docker_runner(tmp_path):
    runner = FakeDockerRunner()
    results_path = tmp_path / "fake_docker.json"
    results = run_sandbox_v3_evaluation(
        results_path=results_path,
        config=SandboxV3Config(backend="docker"),
        build_image=True,
        run_comparison=False,
        latency_runs=1,
        runner=runner,
        which=lambda name: "C:/docker/docker.exe",
    )
    assert results["summary"]["backend_used"] == "docker"
    assert results["summary"]["docker_available"] is True
    assert results["summary"]["docker_image_available"] is True
    assert results["summary"]["docker_build_ok"] is True
    assert results["summary"]["docker_build_time_s"] is not None
    assert results["summary"]["docker_image_size_bytes"] == 210000000
    assert results["summary"]["docker_image_size_human"] == "210.0 MB"
    assert results["summary"]["isolation_checks_total"] >= 16
    assert results["summary"]["tasks_total"] == 10
    assert results["docker"]["build"]["ok"] is True
    assert results["docker"]["image_size_human"] == "210.0 MB"
    assert results["comparison"] is None
    assert results_path.exists()


def test_main_cli_tiny(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sandbox_module,
        "detect_docker",
        lambda config=None, **kwargs: _unavailable_detection(),
    )
    results_path = tmp_path / "cli.json"
    code = main(
        [
            "--results",
            str(results_path),
            "--backend",
            "docker",
            "--skip-comparison",
            "--latency-runs",
            "1",
        ]
    )
    assert code == 1
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded["blocked"] is True
    assert loaded["verdict"].startswith("blocked:")
    assert loaded["summary"]["backend_used"] == "docker"


def test_config_validation():
    with pytest.raises(ValueError):
        SandboxV3Config(backend="bogus")
    with pytest.raises(ValueError):
        SandboxV3Config(timeout_s=0)
    with pytest.raises(ValueError):
        SandboxV3Config(memory_limit_mb=0)
    with pytest.raises(ValueError):
        SandboxV3Config(cpu_limit_s=0)
