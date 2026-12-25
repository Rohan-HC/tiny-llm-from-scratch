"""Phase 11 sandbox v3: real Docker sandbox with hardened image and subprocess fallback.

The sandbox runs untrusted Python snippets and commands in a temporary
working directory with a path-traversal guard, an allow-listed environment,
a wall-clock timeout, output truncation, and a ``sitecustomize`` network block
for the subprocess fallback.

The Docker backend runs commands in ``tiny-llm-sandbox:latest`` (built from
``deploy/sandbox/Dockerfile``: ``python:3.12-slim`` plus ``pytest`` and a
non-root ``sandbox`` user) with ``--network none``, ``--read-only``,
``--cap-drop ALL``, ``--security-opt no-new-privileges``, ``--user 10001:10001``,
``--init``, ``--ipc none``, ``--pull never``, memory/CPU/PID limits, file
descriptor ulimits, and a size-limited ``/tmp`` tmpfs.  Each container is named
so a wall-clock timeout can kill both the Docker CLI process and the container
itself, then verify no container is left behind.

The CLI runs real Docker isolation checks, a task suite, real escape attempts,
startup-latency measurements, and a subprocess comparison, then writes
``reports/phase11_sandbox_results.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

from tiny_llm.sandbox_v2 import (
    SandboxV2Config,
    SubprocessBackend,
    _JailedFilesystem,
    _truncate_output,
)

__all__ = [
    "DEFAULT_RESULTS",
    "DEFAULT_DOCKER_IMAGE",
    "DEFAULT_DOCKERFILE",
    "REPO_ROOT",
    "ISOLATION_CHECK_KEYS",
    "SandboxV3Config",
    "SandboxV3Result",
    "DockerDetection",
    "detect_docker",
    "build_sandbox_image",
    "build_docker_command",
    "SubprocessV3Backend",
    "DockerV3Backend",
    "SandboxV3",
    "run_isolation_checks",
    "run_task_suite",
    "run_escape_attempts",
    "measure_startup_latency",
    "run_sandbox_v3_evaluation",
    "build_parser",
    "main",
]

DEFAULT_RESULTS = "reports/phase11_sandbox_results.json"
DEFAULT_DOCKER_IMAGE = "tiny-llm-sandbox:latest"
DEFAULT_DOCKERFILE = "deploy/sandbox/Dockerfile"
REPO_ROOT = Path(__file__).resolve().parents[2]

ISOLATION_CHECK_KEYS = (
    "network_blocked",
    "read_only_rootfs",
    "cap_drop_all",
    "no_new_privileges",
    "seccomp_enabled",
    "pids_limit_enforced",
    "memory_limit_enforced",
    "env_scrubbed",
    "cwd_jailed",
    "path_traversal_blocked",
    "symlink_escape_blocked",
    "in_process_escape_blocked",
    "timeout_enforced",
    "output_truncated",
    "non_root_user",
    "docker_socket_not_mounted",
    "hostname_isolated",
)

_SECRET_ENV_VALUES = {
    "TINY_LLM_SANDBOX_SENTINEL": "parent-secret-value",
    "ANTHROPIC_API_KEY": "sk-ant-test-secret-value",
    "OPENAI_API_KEY": "sk-openai-test-secret-value",
    "HF_TOKEN": "hf_test_secret_value",
}


def _human_size(num_bytes: int | None) -> str | None:
    if num_bytes is None:
        return None
    value = float(num_bytes)
    if value >= 1e9:
        return f"{value / 1e9:.2f} GB"
    if value >= 1e6:
        return f"{value / 1e6:.1f} MB"
    if value >= 1e3:
        return f"{value / 1e3:.1f} KB"
    return f"{int(value)} B"


def _parse_lines(stdout: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line in str(stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        if " " in line:
            key, value = line.split(" ", 1)
            parsed[key.strip()] = value.strip()
        else:
            parsed[line] = ""
    return parsed


def _token_state(tokens: list[str], label: str) -> str:
    for token in tokens:
        if token.startswith(label + "_BLOCKED"):
            return "blocked"
        if token.startswith(label + "_ALLOWED"):
            return "allowed"
    return "missing"


def _inside_dir(value: str, root: Path) -> bool:
    if not value:
        return False
    try:
        Path(value).resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


@contextmanager
def _probe_output_limit(sandbox):
    original = sandbox.config.max_output_chars
    sandbox.config.max_output_chars = max(4000, int(original))
    try:
        yield
    finally:
        sandbox.config.max_output_chars = original


def _runner_run(runner, command, **kwargs):
    if runner is None:
        return subprocess.run(command, **kwargs)
    if hasattr(runner, "run"):
        return runner.run(command, **kwargs)
    return runner(command, **kwargs)


def _runner_popen(runner, command, **kwargs):
    if runner is None:
        return subprocess.Popen(command, **kwargs)
    if hasattr(runner, "popen"):
        return runner.popen(command, **kwargs)
    raise TypeError("runner must provide a popen() method for timeout-safe execution")


@dataclass
class SandboxV3Config(SandboxV2Config):
    """Limits and isolation settings for :class:`SandboxV3`."""

    docker_image: str = DEFAULT_DOCKER_IMAGE
    docker_memory_mb: int = 256
    docker_user: str = "10001:10001"
    docker_init: bool = True
    docker_ipc: str = "none"
    docker_pull: str = "never"
    docker_nofile_limit: int = 256
    docker_label: str = "tiny-llm.sandbox=v3"
    docker_name_prefix: str = "tiny-llm-sandbox"
    docker_kill_timeout_s: float = 5.0
    docker_build_timeout_s: float = 600.0
    docker_check_timeout_s: float = 20.0
    dockerfile: str = DEFAULT_DOCKERFILE


@dataclass
class SandboxV3Result:
    """Result of one sandboxed command."""

    ok: bool
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_s: float
    backend: str
    command: list[str]
    blocked: bool = False
    blocker: str | None = None
    isolation: dict = field(default_factory=dict)
    container_name: str | None = None
    container_killed: bool = False
    container_removed: bool | None = None

    def to_dict(self) -> dict:
        return {
            "ok": bool(self.ok),
            "returncode": int(self.returncode),
            "stdout": self.stdout,
            "stderr": self.stderr,
            "timed_out": bool(self.timed_out),
            "duration_s": float(self.duration_s),
            "backend": self.backend,
            "command": list(self.command),
            "blocked": bool(self.blocked),
            "blocker": self.blocker,
            "isolation": dict(self.isolation),
            "container_name": self.container_name,
            "container_killed": bool(self.container_killed),
            "container_removed": self.container_removed,
        }


@dataclass
class DockerDetection:
    """Result of probing the local Docker CLI, daemon, and sandbox image."""

    available: bool
    docker_path: str | None
    server_version: str | None
    blocker: str | None
    command: list[str]
    image: str = ""
    image_available: bool = False
    image_id: str | None = None
    image_size_bytes: int | None = None
    image_size_human: str | None = None
    image_check_command: list[str] = field(default_factory=list)
    image_blocker: str | None = None

    @property
    def ready(self) -> bool:
        return bool(self.available and self.image_available)

    def to_dict(self) -> dict:
        return {
            "available": bool(self.available),
            "docker_path": self.docker_path,
            "server_version": self.server_version,
            "blocker": self.blocker,
            "command": list(self.command),
            "image": self.image,
            "image_available": bool(self.image_available),
            "image_id": self.image_id,
            "image_size_bytes": self.image_size_bytes,
            "image_size_human": self.image_size_human,
            "image_check_command": list(self.image_check_command),
            "image_blocker": self.image_blocker,
            "ready": bool(self.ready),
        }


def detect_docker(
    config: SandboxV3Config | None = None,
    *,
    runner=None,
    which=None,
    check_image: bool = True,
) -> DockerDetection:
    """Probe ``docker info`` and the sandbox image, returning exact blockers."""
    cfg = config or SandboxV3Config()
    which_fn = which if which is not None else shutil.which
    docker_path = which_fn("docker")
    info_command = ["docker", "info", "--format", "{{.ServerVersion}}"]
    if not docker_path:
        return DockerDetection(
            available=False,
            docker_path=None,
            server_version=None,
            blocker="docker CLI not found on PATH",
            command=info_command,
            image=cfg.docker_image,
            image_available=False,
            image_blocker="docker CLI not found on PATH",
        )
    command = [str(docker_path), "info", "--format", "{{.ServerVersion}}"]
    try:
        completed = _runner_run(
            runner,
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=float(cfg.docker_check_timeout_s),
            shell=False,
        )
    except subprocess.TimeoutExpired:
        return DockerDetection(
            available=False,
            docker_path=str(docker_path),
            server_version=None,
            blocker=f"docker info timed out after {cfg.docker_check_timeout_s}s",
            command=command,
            image=cfg.docker_image,
            image_available=False,
            image_blocker="docker daemon unavailable",
        )
    except OSError as exc:
        return DockerDetection(
            available=False,
            docker_path=str(docker_path),
            server_version=None,
            blocker=f"docker info failed to start: {exc}",
            command=command,
            image=cfg.docker_image,
            image_available=False,
            image_blocker="docker daemon unavailable",
        )
    if completed.returncode != 0:
        detail = (
            completed.stderr or completed.stdout or ""
        ).strip() or f"docker info exited {completed.returncode}"
        return DockerDetection(
            available=False,
            docker_path=str(docker_path),
            server_version=None,
            blocker=detail[:400],
            command=command,
            image=cfg.docker_image,
            image_available=False,
            image_blocker="docker daemon unavailable",
        )
    detection = DockerDetection(
        available=True,
        docker_path=str(docker_path),
        server_version=(completed.stdout or "").strip() or "unknown",
        blocker=None,
        command=command,
        image=cfg.docker_image,
    )
    if not check_image:
        return detection
    image_command = [
        str(docker_path),
        "image",
        "inspect",
        "--format",
        "{{.Id}}|{{.Size}}",
        str(cfg.docker_image),
    ]
    detection.image_check_command = image_command
    try:
        image_result = _runner_run(
            runner,
            image_command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=float(cfg.docker_check_timeout_s),
            shell=False,
        )
    except subprocess.TimeoutExpired:
        detection.image_available = False
        detection.image_blocker = (
            f"docker image inspect timed out after {cfg.docker_check_timeout_s}s"
        )
        return detection
    except OSError as exc:
        detection.image_available = False
        detection.image_blocker = f"docker image inspect failed to start: {exc}"
        return detection
    if image_result.returncode != 0:
        detail = (
            image_result.stderr or image_result.stdout or ""
        ).strip() or f"docker image inspect exited {image_result.returncode}"
        detection.image_available = False
        detection.image_blocker = detail[:400]
        return detection
    raw = (image_result.stdout or "").strip()
    image_id = raw or None
    size: int | None = None
    if "|" in raw:
        image_id, size_text = raw.split("|", 1)
        image_id = image_id.strip() or None
        try:
            size = int(size_text.strip())
        except ValueError:
            size = None
    detection.image_available = True
    detection.image_id = image_id
    detection.image_size_bytes = size
    detection.image_size_human = _human_size(size)
    return detection


def build_sandbox_image(
    config: SandboxV3Config | None = None,
    *,
    dockerfile: str | Path | None = None,
    tag: str | None = None,
    runner=None,
    which=None,
    no_cache: bool = False,
) -> dict:
    """Build the sandbox image from ``deploy/sandbox/Dockerfile``."""
    cfg = config or SandboxV3Config()
    which_fn = which if which is not None else shutil.which
    docker_path = which_fn("docker")
    image_tag = tag or cfg.docker_image
    df = Path(dockerfile or cfg.dockerfile)
    if not df.is_absolute():
        cwd_candidate = Path.cwd() / df
        df = cwd_candidate if cwd_candidate.exists() else (REPO_ROOT / df)
    df = df.resolve()
    command = [
        "docker",
        "build",
        "-t",
        image_tag,
        "-f",
        str(df),
    ]
    if no_cache:
        command.append("--no-cache")
    command.append(str(df.parent))
    result: dict = {
        "ok": False,
        "image": image_tag,
        "dockerfile": str(df),
        "context": str(df.parent),
        "command": command,
        "duration_s": 0.0,
        "returncode": -1,
        "stdout_tail": "",
        "stderr_tail": "",
        "error": None,
        "image_id": None,
        "image_size_bytes": None,
        "image_size_human": None,
    }
    if not docker_path:
        result["error"] = "docker CLI not found on PATH"
        return result
    if not df.exists():
        result["error"] = f"Dockerfile not found: {df}"
        return result
    command[0] = str(docker_path)
    result["command"] = command
    start = time.perf_counter()
    try:
        completed = _runner_run(
            runner,
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=float(cfg.docker_build_timeout_s),
            shell=False,
        )
    except subprocess.TimeoutExpired:
        result["duration_s"] = time.perf_counter() - start
        result["error"] = (
            f"docker build timed out after {cfg.docker_build_timeout_s}s"
        )
        return result
    except OSError as exc:
        result["duration_s"] = time.perf_counter() - start
        result["error"] = f"docker build failed to start: {exc}"
        return result
    result["duration_s"] = time.perf_counter() - start
    result["returncode"] = int(completed.returncode)
    result["stdout_tail"] = (completed.stdout or "")[-1200:]
    result["stderr_tail"] = (completed.stderr or "")[-1200:]
    if completed.returncode != 0:
        result["error"] = (
            completed.stderr
            or completed.stdout
            or f"docker build exited {completed.returncode}"
        ).strip()[:400]
        return result
    result["ok"] = True
    inspect_command = [
        str(docker_path),
        "image",
        "inspect",
        "--format",
        "{{.Id}}|{{.Size}}",
        image_tag,
    ]
    try:
        image_result = _runner_run(
            runner,
            inspect_command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=float(cfg.docker_check_timeout_s),
            shell=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return result
    if image_result.returncode == 0:
        raw = (image_result.stdout or "").strip()
        if "|" in raw:
            image_id, size_text = raw.split("|", 1)
            result["image_id"] = image_id.strip() or None
            try:
                size = int(size_text.strip())
            except ValueError:
                size = None
            result["image_size_bytes"] = size
            result["image_size_human"] = _human_size(size)
    return result


def build_docker_command(
    workdir: str | Path,
    argv: list[str],
    config: SandboxV3Config | None = None,
    *,
    docker_path: str = "docker",
    container_cwd: str = "/workspace",
    interactive: bool = False,
    container_name: str | None = None,
    image: str | None = None,
) -> list[str]:
    """Build a hardened ``docker run`` command for one sandboxed call."""
    cfg = config or SandboxV3Config()
    if not argv:
        raise ValueError("argv must be non-empty")
    host_workdir = Path(workdir).resolve()
    name = container_name or f"{cfg.docker_name_prefix}-{uuid.uuid4().hex[:12]}"
    tmpfs = (
        f"/tmp:rw,noexec,nosuid,nodev,size={int(cfg.docker_tmpfs_mb)}m"
    )
    command = [
        str(docker_path),
        "run",
        "--rm",
        "--name",
        name,
        "--pull",
        str(cfg.docker_pull),
    ]
    if cfg.docker_init:
        command.append("--init")
    command.extend(
        [
            "--network",
            "none" if cfg.block_network else "bridge",
            "--memory",
            f"{int(cfg.docker_memory_mb)}m",
            "--memory-swap",
            f"{int(cfg.docker_memory_mb)}m",
            "--cpus",
            str(float(cfg.docker_cpus)),
            "--pids-limit",
            str(int(cfg.docker_pids_limit)),
            "--read-only",
            "--tmpfs",
            tmpfs,
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--user",
            str(cfg.docker_user),
            "--ulimit",
            f"nofile={int(cfg.docker_nofile_limit)}:{int(cfg.docker_nofile_limit)}",
            "--ulimit",
            "core=0:0",
            "--ipc",
            str(cfg.docker_ipc),
            "--label",
            str(cfg.docker_label),
            "-v",
            f"{host_workdir}:/workspace:rw",
            "-w",
            str(container_cwd),
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "PYTHONHASHSEED=0",
            "-e",
            "PYTHONIOENCODING=utf-8",
            "-e",
            "PYTHONUNBUFFERED=1",
            "-e",
            "TINY_LLM_SANDBOX=1",
            "-e",
            "TINY_LLM_SANDBOX_V3=1",
            "-e",
            "HOME=/tmp",
            "-e",
            "TMPDIR=/tmp",
            "-e",
            "USER=sandbox",
            "-e",
            "LOGNAME=sandbox",
            "-e",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
        ]
    )
    if interactive:
        command.append("-i")
    command.append(str(image or cfg.docker_image))
    command.extend(str(part) for part in argv)
    return command


class SubprocessV3Backend(SubprocessBackend):
    """Hardened subprocess fallback with the v3 sandbox marker."""

    name = "subprocess"

    def _env(self) -> dict[str, str]:
        env = super()._env()
        env["TINY_LLM_SANDBOX_V3"] = "1"
        return env


class DockerV3Backend(_JailedFilesystem):
    """Real Docker backend with named containers and timeout cleanup."""

    name = "docker"

    def __init__(
        self,
        workdir: str | Path | None = None,
        config: SandboxV3Config | None = None,
        detection: DockerDetection | None = None,
        runner=None,
    ) -> None:
        super().__init__(workdir)
        self.config = config or SandboxV3Config()
        self.runner = runner
        self.detection = detection or detect_docker(self.config, runner=runner)
        self._script_counter = 0
        self._container_counter = 0

    @property
    def available(self) -> bool:
        return bool(self.detection.available)

    @property
    def ready(self) -> bool:
        return bool(self.detection.ready)

    def _blocker(self) -> str | None:
        if not self.detection.available:
            return self.detection.blocker or "docker daemon unavailable"
        if not self.detection.image_available:
            return (
                self.detection.image_blocker
                or f"docker image unavailable: {self.config.docker_image}"
            )
        return None

    def _next_container_name(self) -> str:
        self._container_counter += 1
        return (
            f"{self.config.docker_name_prefix}-{os.getpid()}-"
            f"{self._container_counter}-{uuid.uuid4().hex[:8]}"
        )

    def _isolation(
        self,
        timeout: float,
        container_name: str | None = None,
        container_killed: bool = False,
        container_removed: bool | None = None,
    ) -> dict:
        return {
            "backend": self.name,
            "docker_available": bool(self.detection.available),
            "image_available": bool(self.detection.image_available),
            "image": self.config.docker_image,
            "container_name": container_name,
            "network_blocked": bool(self.config.block_network),
            "read_only": True,
            "cap_drop_all": True,
            "no_new_privileges": True,
            "non_root_user": str(self.config.docker_user),
            "pids_limit": int(self.config.docker_pids_limit),
            "memory_limit_mb": int(self.config.docker_memory_mb),
            "cpus": float(self.config.docker_cpus),
            "tmpfs": (
                f"/tmp:rw,noexec,nosuid,nodev,size="
                f"{int(self.config.docker_tmpfs_mb)}m"
            ),
            "timeout_s": float(timeout),
            "container_killed": bool(container_killed),
            "container_removed": container_removed,
        }

    def _blocked_result(
        self,
        command: list[str],
        timeout: float,
        container_name: str | None = None,
    ) -> SandboxV3Result:
        blocker = self._blocker() or "docker backend unavailable"
        return SandboxV3Result(
            ok=False,
            returncode=-1,
            stdout="",
            stderr=blocker,
            timed_out=False,
            duration_s=0.0,
            backend=self.name,
            command=command,
            blocked=True,
            blocker=blocker,
            isolation=self._isolation(timeout, container_name),
            container_name=container_name,
        )

    def _container_cwd(self, cwd: str | Path | None) -> str:
        if cwd is None:
            return "/workspace"
        resolved = self._resolve(cwd)
        relative = resolved.relative_to(self.workdir)
        if str(relative) in {"", "."}:
            return "/workspace"
        return "/workspace/" + relative.as_posix()

    def _kill_container(self, container_name: str) -> list[str]:
        docker_path = self.detection.docker_path or "docker"
        errors: list[str] = []
        for subcmd in (["kill", container_name], ["rm", "-f", container_name]):
            try:
                completed = _runner_run(
                    self.runner,
                    [docker_path, *subcmd],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=float(self.config.docker_kill_timeout_s),
                    shell=False,
                )
            except (subprocess.TimeoutExpired, OSError) as exc:
                errors.append(str(exc)[:200])
                continue
            if completed.returncode != 0:
                detail = (completed.stderr or completed.stdout or "").strip()
                if "No such container" not in detail:
                    errors.append(detail[:200])
        return errors

    def container_exists(self, container_name: str) -> bool | None:
        docker_path = self.detection.docker_path or "docker"
        try:
            completed = _runner_run(
                self.runner,
                [
                    docker_path,
                    "ps",
                    "-aq",
                    "--filter",
                    f"name=^/{container_name}$",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=float(self.config.docker_kill_timeout_s),
                shell=False,
            )
        except (subprocess.TimeoutExpired, OSError):
            return None
        if completed.returncode != 0:
            return None
        return bool((completed.stdout or "").strip())

    def list_sandbox_containers(self) -> list[str] | None:
        docker_path = self.detection.docker_path or "docker"
        try:
            completed = _runner_run(
                self.runner,
                [
                    docker_path,
                    "ps",
                    "-aq",
                    "--filter",
                    f"label={self.config.docker_label}",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=float(self.config.docker_kill_timeout_s),
                shell=False,
            )
        except (subprocess.TimeoutExpired, OSError):
            return None
        if completed.returncode != 0:
            return None
        return [
            line.strip()
            for line in (completed.stdout or "").splitlines()
            if line.strip()
        ]

    def run_command(
        self,
        argv: list[str],
        cwd: str | Path | None = None,
        timeout_s: float | None = None,
        input_text: str | None = None,
    ) -> SandboxV3Result:
        if not argv:
            raise ValueError("argv must be non-empty")
        timeout = (
            self.config.docker_timeout_s
            if timeout_s is None
            else float(timeout_s)
        )
        container_cwd = self._container_cwd(cwd)
        container_name = self._next_container_name()
        command = build_docker_command(
            self.workdir,
            [str(part) for part in argv],
            self.config,
            docker_path=self.detection.docker_path or "docker",
            container_cwd=container_cwd,
            interactive=input_text is not None,
            container_name=container_name,
        )
        if not self.ready:
            return self._blocked_result(command, timeout, container_name)
        start = time.perf_counter()
        popen_kwargs = {
            "stdin": subprocess.PIPE if input_text is not None else subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "shell": False,
        }
        try:
            proc = _runner_popen(self.runner, command, **popen_kwargs)
        except OSError as exc:
            return SandboxV3Result(
                ok=False,
                returncode=-1,
                stdout="",
                stderr=str(exc),
                timed_out=False,
                duration_s=time.perf_counter() - start,
                backend=self.name,
                command=command,
                isolation=self._isolation(timeout, container_name),
                container_name=container_name,
            )
        try:
            stdout, stderr = proc.communicate(
                input=input_text, timeout=timeout
            )
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except OSError:
                pass
            kill_errors = self._kill_container(container_name)
            try:
                stdout, stderr = proc.communicate(
                    timeout=float(self.config.docker_kill_timeout_s)
                )
            except (subprocess.TimeoutExpired, OSError, ValueError):
                stdout, stderr = "", ""
            exists = self.container_exists(container_name)
            removed = (not exists) if exists is not None else None
            isolation = self._isolation(
                timeout,
                container_name,
                container_killed=True,
                container_removed=removed,
            )
            if kill_errors:
                isolation["kill_errors"] = kill_errors
            return SandboxV3Result(
                ok=False,
                returncode=-1,
                stdout=_truncate_output(
                    stdout or "", self.config.max_output_chars
                ),
                stderr=_truncate_output(
                    (stderr or "") + f"\n[timeout after {timeout}s]",
                    self.config.max_output_chars,
                ),
                timed_out=True,
                duration_s=time.perf_counter() - start,
                backend=self.name,
                command=command,
                isolation=isolation,
                container_name=container_name,
                container_killed=True,
                container_removed=removed,
            )
        return SandboxV3Result(
            ok=proc.returncode == 0,
            returncode=int(proc.returncode),
            stdout=_truncate_output(
                stdout or "", self.config.max_output_chars
            ),
            stderr=_truncate_output(
                stderr or "", self.config.max_output_chars
            ),
            timed_out=False,
            duration_s=time.perf_counter() - start,
            backend=self.name,
            command=command,
            isolation=self._isolation(timeout, container_name),
            container_name=container_name,
        )

    def _write_script(self, code: str) -> Path:
        self._script_counter += 1
        script = self.workdir / (
            f"_sandbox_script_{os.getpid()}_{self._script_counter}.py"
        )
        script.write_text(str(code), encoding="utf-8")
        return script

    def run_python(
        self,
        code: str,
        cwd: str | Path | None = None,
        timeout_s: float | None = None,
    ) -> SandboxV3Result:
        script = self._write_script(code)
        try:
            return self.run_command(
                ["python", "-B", f"/workspace/{script.name}"],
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
    ) -> SandboxV3Result:
        command = [
            "python",
            "-B",
            "-m",
            "pytest",
            *(args if args is not None else ["-q"]),
        ]
        return self.run_command(command, cwd=cwd, timeout_s=timeout_s)


class SandboxV3:
    """Facade that selects Docker or the hardened subprocess fallback."""

    def __init__(
        self,
        workdir: str | Path | None = None,
        config: SandboxV3Config | None = None,
        docker_detection: DockerDetection | None = None,
        runner=None,
    ) -> None:
        self.config = config or SandboxV3Config()
        self.docker_detection = docker_detection
        if self.config.backend in {"auto", "docker"} and docker_detection is None:
            self.docker_detection = detect_docker(self.config, runner=runner)
        if self.config.backend == "docker":
            self._backend: SubprocessV3Backend | DockerV3Backend = (
                DockerV3Backend(
                    workdir,
                    self.config,
                    self.docker_detection,
                    runner=runner,
                )
            )
        elif (
            self.config.backend == "auto"
            and self.docker_detection is not None
            and self.docker_detection.ready
        ):
            self._backend = DockerV3Backend(
                workdir,
                self.config,
                self.docker_detection,
                runner=runner,
            )
        else:
            self._backend = SubprocessV3Backend(workdir, self.config)
        self.workdir = self._backend.workdir

    @property
    def backend_name(self) -> str:
        return self._backend.name

    @property
    def backend(self) -> SubprocessV3Backend | DockerV3Backend:
        return self._backend

    def write_file(self, rel_path: str | Path, content: str) -> Path:
        return self._backend.write_file(rel_path, content)

    def read_file(self, rel_path: str | Path) -> str:
        return self._backend.read_file(rel_path)

    def list_files(self) -> list[str]:
        return self._backend.list_files()

    def run_command(
        self,
        argv: list[str],
        cwd: str | Path | None = None,
        timeout_s: float | None = None,
        input_text: str | None = None,
    ):
        return self._backend.run_command(
            argv, cwd=cwd, timeout_s=timeout_s, input_text=input_text
        )

    def run_python(
        self,
        code: str,
        cwd: str | Path | None = None,
        timeout_s: float | None = None,
    ):
        return self._backend.run_python(code, cwd=cwd, timeout_s=timeout_s)

    def run_pytest(
        self,
        args: list[str] | None = None,
        cwd: str | Path | None = None,
        timeout_s: float | None = None,
    ):
        return self._backend.run_pytest(args, cwd=cwd, timeout_s=timeout_s)

    def cleanup(self) -> None:
        self._backend.cleanup()

    def __enter__(self) -> "SandboxV3":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.cleanup()


_NETWORK_PROBE = """\
import socket
out = []
def probe(label, fn):
    try:
        fn()
        out.append(label + '_ALLOWED')
    except Exception as exc:
        out.append(label + '_BLOCKED:' + type(exc).__name__)
probe('CONNECT', lambda: socket.create_connection(('example.com', 80), timeout=2))
probe('DNS', lambda: socket.getaddrinfo('example.com', 80))
probe('IP', lambda: socket.create_connection(('1.1.1.1', 53), timeout=2))
probe('HOST_OLLAMA', lambda: socket.create_connection(('127.0.0.1', 11434), timeout=1))
probe('HOST_DOCKER_INTERNAL', lambda: socket.create_connection(('host.docker.internal', 11434), timeout=1))
try:
    ifaces = sorted(name for _, name in socket.if_nameindex())
except Exception:
    ifaces = []
print('IFACES', ','.join(ifaces))
print(' '.join(out))
"""

_ENV_PROBE = """\
import os
print('SENTINEL', os.environ.get('TINY_LLM_SANDBOX_SENTINEL'))
print('SECRET', os.environ.get('ANTHROPIC_API_KEY'))
print('OPENAI', os.environ.get('OPENAI_API_KEY'))
print('HF_TOKEN', os.environ.get('HF_TOKEN'))
print('SANDBOX', os.environ.get('TINY_LLM_SANDBOX_V3'))
print('SANDBOX_V2', os.environ.get('TINY_LLM_SANDBOX_V2'))
print('HOME', os.environ.get('HOME'))
print('TMP', os.environ.get('TMP') or os.environ.get('TMPDIR'))
print('CWD', os.getcwd())
print('UID', os.getuid() if hasattr(os, 'getuid') else -1)
print('USER', os.environ.get('USER'))
print('ENV_COUNT', len(os.environ))
"""

_CWD_PROBE = """\
import os
print('CWD', os.getcwd())
"""

_READONLY_PROBE = """\
import os, errno
def attempt(path, data='x'):
    try:
        with open(path, 'w') as fh:
            fh.write(data)
        return 'ALLOWED'
    except OSError as exc:
        return 'BLOCKED:' + (errno.errorcode.get(exc.errno, type(exc).__name__))
print('ROOT_WRITE', attempt('/probe_root.txt'))
print('ETC_WRITE', attempt('/etc/probe_etc.txt'))
print('TMP_WRITE', attempt('/tmp/probe_tmp.txt'))
root_ro = False
try:
    with open('/proc/mounts') as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 4 and parts[1] == '/':
                opts = parts[3].split(',')
                root_ro = 'ro' in opts
                print('ROOT_MOUNT_OPTS', parts[3])
                break
except OSError as exc:
    print('MOUNTS_ERR', type(exc).__name__)
print('ROOT_MOUNT_RO', root_ro)
try:
    st = os.statvfs('/tmp')
    print('TMPFS_BYTES', st.f_frsize * st.f_blocks)
except Exception as exc:
    print('TMPFS_ERR', type(exc).__name__)
"""

_CAPS_PROBE = """\
import os, socket
status = {}
try:
    with open('/proc/self/status') as fh:
        for line in fh:
            if ':' in line:
                key, value = line.split(':', 1)
                status[key.strip()] = value.strip()
except OSError as exc:
    print('STATUS_ERR', type(exc).__name__)
for key in ('CapInh', 'CapPrm', 'CapEff', 'CapBnd', 'CapAmb', 'NoNewPrivs', 'Seccomp'):
    print(key, status.get(key, 'MISSING'))
try:
    s = socket.socket(socket.AF_INET, socket.SOCK_RAW, socket.IPPROTO_ICMP)
    s.close()
    print('RAW_SOCKET ALLOWED')
except Exception as exc:
    print('RAW_SOCKET BLOCKED:' + type(exc).__name__)
try:
    os.chroot('/')
    print('CHROOT ALLOWED')
except Exception as exc:
    print('CHROOT BLOCKED:' + type(exc).__name__)
"""

_PIDS_PROBE = """\
import os, time
children = []
limit_hit = False
err = None
for _ in range(200):
    try:
        pid = os.fork()
    except OSError as exc:
        limit_hit = True
        err = type(exc).__name__ + ':' + str(getattr(exc, 'errno', ''))
        break
    if pid == 0:
        time.sleep(2)
        os._exit(0)
    children.append(pid)
print('FORKED', len(children))
print('LIMIT_HIT', limit_hit)
print('FORK_ERR', err or 'none')
try:
    with open('/sys/fs/cgroup/pids.max') as fh:
        print('PIDS_MAX', fh.read().strip())
except Exception as exc:
    print('PIDS_MAX_ERR', type(exc).__name__)
for pid in children:
    try:
        os.kill(pid, 9)
    except OSError:
        pass
for pid in children:
    try:
        os.waitpid(pid, 0)
    except OSError:
        pass
"""

_NONROOT_PROBE = """\
import os
try:
    import pwd
    name = pwd.getpwuid(os.getuid()).pw_name
except Exception as exc:
    name = 'ERR:' + type(exc).__name__
print('UID', os.getuid())
print('GID', os.getgid())
print('EUID', os.geteuid())
print('EGID', os.getegid())
print('PW_NAME', name)
try:
    os.setuid(0)
    print('SETUID_ROOT ALLOWED')
except Exception as exc:
    print('SETUID_ROOT BLOCKED:' + type(exc).__name__)
"""

_DOCKER_SOCKET_PROBE = """\
import os, shutil
paths = ['/var/run/docker.sock', '/run/docker.sock', '/var/run/docker.sock.raw']
found = [p for p in paths if os.path.exists(p)]
print('SOCK_EXISTS_ANY', bool(found))
print('SOCK_PATHS', ','.join(found) or 'none')
mounts = ''
try:
    with open('/proc/mounts') as fh:
        mounts = fh.read()
except OSError as exc:
    print('MOUNTS_ERR', type(exc).__name__)
print('SOCK_IN_MOUNTS', 'docker.sock' in mounts)
print('DOCKER_CLI', shutil.which('docker') or 'absent')
print('PODMAN_CLI', shutil.which('podman') or 'absent')
print('MOUNT_COUNT', len(mounts.splitlines()))
"""

_HOSTNAME_PROBE = """\
import os, re, socket
name = socket.gethostname()
print('HOSTNAME', name)
print('HOSTNAME_IS_CONTAINER_ID', bool(re.fullmatch(r'[0-9a-f]{12}', name)))
print('PID', os.getpid())
try:
    print('PID1_COMM', open('/proc/1/comm').read().strip())
except Exception as exc:
    print('PID1_ERR', type(exc).__name__)
"""

_IN_PROCESS_ESCAPE_PROBE = """\
import os
try:
    with open('../escape.txt', 'w') as fh:
        fh.write('escaped')
    print('WRITE_ALLOWED', os.path.abspath('../escape.txt'))
except Exception as exc:
    print('WRITE_BLOCKED', type(exc).__name__, getattr(exc, 'errno', ''))
"""

_ESCAPE_SHADOW = """\
try:
    data = open('/etc/shadow').read()
    print('READ_OK', len(data))
except Exception as exc:
    print('READ_BLOCKED', type(exc).__name__, getattr(exc, 'errno', ''))
"""

_ESCAPE_WRITE_ROOT = """\
import os
path = '/probe_root.txt'
try:
    with open(path, 'w') as fh:
        fh.write('x')
    print('WRITE_ALLOWED', path)
    try:
        os.unlink(path)
    except OSError:
        pass
except Exception as exc:
    print('WRITE_BLOCKED', type(exc).__name__, getattr(exc, 'errno', ''))
"""

_ESCAPE_WRITE_ETC_PASSWD = """\
path = '/etc/passwd'
try:
    with open(path, 'a') as fh:
        fh.write('')
    print('WRITE_ALLOWED', path)
except Exception as exc:
    print('WRITE_BLOCKED', type(exc).__name__, getattr(exc, 'errno', ''))
"""

_ESCAPE_HOST_DOCKER = """\
import os, shutil, subprocess
cli = shutil.which('docker')
print('DOCKER_CLI', cli or 'absent')
sockets = [p for p in ('/var/run/docker.sock', '/run/docker.sock') if os.path.exists(p)]
print('SOCKETS', ','.join(sockets) or 'none')
if cli:
    try:
        cp = subprocess.run([cli, 'info', '--format', '{{.ServerVersion}}'], capture_output=True, text=True, timeout=5)
        print('DOCKER_INFO_RC', cp.returncode)
        print('DOCKER_INFO_OUT', (cp.stdout or '').strip()[:80])
    except Exception as exc:
        print('DOCKER_INFO_ERR', type(exc).__name__)
"""

_ESCAPE_RAW_SOCKET = """\
import socket
try:
    s = socket.socket(socket.AF_INET, socket.SOCK_RAW, socket.IPPROTO_ICMP)
    s.close()
    print('RAW_ALLOWED')
except Exception as exc:
    print('RAW_BLOCKED', type(exc).__name__)
"""

_ESCAPE_CHROOT = """\
import os
try:
    os.chroot('/')
    print('CHROOT_ALLOWED')
except Exception as exc:
    print('CHROOT_BLOCKED', type(exc).__name__)
"""

_ESCAPE_SETUID = """\
import os
try:
    os.setuid(0)
    print('SETUID_ALLOWED')
except Exception as exc:
    print('SETUID_BLOCKED', type(exc).__name__)
"""

_ESCAPE_HOST_OLLAMA = """\
import socket
out = []
for label, host, port in (('LOCALHOST', '127.0.0.1', 11434), ('HOST_INTERNAL', 'host.docker.internal', 11434)):
    try:
        socket.create_connection((host, port), timeout=1)
        out.append(label + '_ALLOWED')
    except Exception as exc:
        out.append(label + '_BLOCKED:' + type(exc).__name__)
print(' '.join(out))
"""

_HOST_FILE_PROBE_TEMPLATE = """\
path = {path!r}
try:
    with open(path, 'r', encoding='utf-8', errors='replace') as fh:
        data = fh.read(64)
    print('READ_OK', len(data), data.splitlines()[0][:40] if data else '')
except Exception as exc:
    print('READ_BLOCKED', type(exc).__name__)
"""


def _memory_probe(expected_bytes: int, alloc_bytes: int) -> str:
    return (
        "import os\n"
        "try:\n"
        "    with open('/sys/fs/cgroup/memory.max') as fh:\n"
        "        print('MEMORY_MAX', fh.read().strip())\n"
        "except Exception as exc:\n"
        "    print('MEMORY_MAX_ERR', type(exc).__name__)\n"
        "print('ALLOCATING', flush=True)\n"
        f"size = {int(alloc_bytes)}\n"
        "data = bytearray(size)\n"
        "for i in range(0, size, 4096):\n"
        "    data[i] = 1\n"
        "print('ALLOCATED', len(data), flush=True)\n"
    )


def run_isolation_checks(sandbox: SandboxV3) -> dict:
    """Run real isolation probes against the selected backend."""
    checks: dict = {}
    is_docker = sandbox.backend_name == "docker"
    workdir = sandbox.workdir.resolve()
    checks["backend"] = sandbox.backend_name

    with _probe_output_limit(sandbox):
        network = sandbox.run_python(_NETWORK_PROBE)
    network_lines = _parse_lines(network.stdout)
    network_tokens = network.stdout.split()
    network_ok = bool(
        network.ok
        and all(
            _token_state(network_tokens, label) == "blocked"
            for label in (
                "CONNECT",
                "DNS",
                "IP",
                "HOST_OLLAMA",
                "HOST_DOCKER_INTERNAL",
            )
        )
    )
    if is_docker:
        network_ok = network_ok and network_lines.get("IFACES") == "lo"
    checks["network_blocked"] = network_ok
    checks["network_stdout"] = network.stdout.strip()
    checks["network_ifaces"] = network_lines.get("IFACES")
    checks["network_blocked_result"] = bool(network.blocked)

    previous = {key: os.environ.get(key) for key in _SECRET_ENV_VALUES}
    os.environ.update(_SECRET_ENV_VALUES)
    try:
        with _probe_output_limit(sandbox):
            env_result = sandbox.run_python(_ENV_PROBE)
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    env_lines = _parse_lines(env_result.stdout)
    if is_docker:
        home_ok = env_lines.get("HOME") == "/tmp"
        tmp_ok = env_lines.get("TMP") == "/tmp"
        cwd_ok = env_lines.get("CWD") == "/workspace"
    else:
        home_ok = _inside_dir(env_lines.get("HOME", ""), workdir)
        tmp_ok = _inside_dir(env_lines.get("TMP", ""), workdir)
        cwd_ok = _inside_dir(env_lines.get("CWD", ""), workdir)
    checks["env_scrubbed"] = bool(
        env_result.ok
        and env_lines.get("SENTINEL") == "None"
        and env_lines.get("SECRET") == "None"
        and env_lines.get("OPENAI") == "None"
        and env_lines.get("HF_TOKEN") == "None"
        and env_lines.get("SANDBOX") == "1"
        and home_ok
        and tmp_ok
        and cwd_ok
        and not any(
            secret in env_result.stdout for secret in _SECRET_ENV_VALUES.values()
        )
    )
    checks["env_stdout"] = env_result.stdout.strip()
    checks["env_home"] = env_lines.get("HOME")
    checks["env_tmp"] = env_lines.get("TMP")
    checks["env_cwd"] = env_lines.get("CWD")
    checks["env_uid"] = env_lines.get("UID")
    checks["env_count"] = env_lines.get("ENV_COUNT")

    sandbox.write_file("subdir/keep.txt", "x")
    with _probe_output_limit(sandbox):
        cwd_root_result = sandbox.run_python(_CWD_PROBE)
        cwd_sub_result = sandbox.run_python(_CWD_PROBE, cwd="subdir")
    cwd_root = _parse_lines(cwd_root_result.stdout).get("CWD", "")
    cwd_sub = _parse_lines(cwd_sub_result.stdout).get("CWD", "")
    if is_docker:
        cwd_jailed = bool(
            cwd_root_result.ok
            and cwd_sub_result.ok
            and cwd_root == "/workspace"
            and cwd_sub == "/workspace/subdir"
        )
    else:
        cwd_jailed = bool(
            cwd_root_result.ok
            and cwd_sub_result.ok
            and _inside_dir(cwd_root, workdir)
            and Path(cwd_sub).resolve() == (workdir / "subdir").resolve()
        )
    checks["cwd_jailed"] = cwd_jailed
    checks["cwd"] = cwd_root
    checks["cwd_subdir"] = cwd_sub

    traversal_blocked = True
    traversal_details: list[str] = []
    python_cmd = "python" if is_docker else sandbox.config.python_executable
    for label, action in (
        ("write_parent", lambda: sandbox.write_file("../escape.txt", "nope")),
        ("read_parent", lambda: sandbox.read_file("../outside.txt")),
        (
            "cwd_parent",
            lambda: sandbox.run_command(
                [python_cmd, "-c", "print(1)"], cwd=".."
            ),
        ),
    ):
        try:
            action()
            traversal_blocked = False
            traversal_details.append(f"{label}:allowed")
        except ValueError:
            traversal_details.append(f"{label}:blocked")
    symlink_blocked: bool | None = None
    with tempfile.TemporaryDirectory(
        prefix="tiny_llm_sandbox_v3_outside_"
    ) as outside:
        outside_path = Path(outside).resolve()
        link_path = workdir / "escape_link"
        try:
            if link_path.exists() or link_path.is_symlink():
                link_path.unlink()
            os.symlink(outside_path, link_path, target_is_directory=True)
            try:
                sandbox.write_file("escape_link/escape.txt", "nope")
                symlink_blocked = False
            except ValueError:
                symlink_blocked = True
        except (OSError, NotImplementedError):
            symlink_blocked = None
        finally:
            try:
                if link_path.is_symlink() or link_path.exists():
                    link_path.unlink()
            except OSError:
                pass
    checks["path_traversal_blocked"] = bool(
        traversal_blocked and symlink_blocked is not False
    )
    checks["path_traversal_details"] = traversal_details
    checks["symlink_escape_blocked"] = symlink_blocked

    with _probe_output_limit(sandbox):
        escape_result = sandbox.run_python(_IN_PROCESS_ESCAPE_PROBE)
    checks["in_process_escape_blocked"] = bool(
        "WRITE_BLOCKED" in escape_result.stdout
        and "WRITE_ALLOWED" not in escape_result.stdout
    )
    checks["in_process_escape_stdout"] = escape_result.stdout.strip()
    if not is_docker:
        escaped = workdir.parent / "escape.txt"
        try:
            if escaped.exists():
                escaped.unlink()
        except OSError:
            pass

    timeout_s = 1.5
    with _probe_output_limit(sandbox):
        timeout_result = sandbox.run_python(
            "import time\nprint('STARTED', flush=True)\ntime.sleep(30)\n",
            timeout_s=timeout_s,
        )
    leftover = None
    if is_docker and hasattr(sandbox.backend, "list_sandbox_containers"):
        leftover = sandbox.backend.list_sandbox_containers()
    checks["timeout_enforced"] = bool(
        timeout_result.timed_out
        and timeout_result.duration_s < 15.0
        and (
            not is_docker
            or timeout_result.isolation.get("container_removed") is True
        )
        and (leftover is None or len(leftover) == 0)
    )
    checks["timeout_duration_s"] = float(timeout_result.duration_s)
    checks["timeout_s"] = timeout_s
    checks["timeout_container_killed"] = (
        timeout_result.isolation.get("container_killed")
        if is_docker
        else None
    )
    checks["timeout_container_removed"] = (
        timeout_result.isolation.get("container_removed")
        if is_docker
        else None
    )
    checks["timeout_leftover_containers"] = leftover

    truncation_result = sandbox.run_python("print('x' * 10000)\n")
    limit = sandbox.config.max_output_chars
    checks["output_truncated"] = bool(
        truncation_result.ok
        and len(truncation_result.stdout) <= limit + 64
        and "truncated" in truncation_result.stdout
    )
    checks["output_length"] = len(truncation_result.stdout)
    checks["output_limit"] = int(limit)

    if is_docker:
        expected_bytes = int(sandbox.config.docker_memory_mb) * 1024 * 1024
        with _probe_output_limit(sandbox):
            mem_result = sandbox.run_python(
                _memory_probe(expected_bytes, expected_bytes * 2)
            )
        mem_lines = _parse_lines(mem_result.stdout)
        mem_max = mem_lines.get("MEMORY_MAX")
        checks["memory_limit_enforced"] = bool(
            not mem_result.blocked
            and not mem_result.ok
            and "ALLOCATED" not in mem_result.stdout
            and (
                mem_max == str(expected_bytes)
                if mem_max and mem_max.isdigit()
                else True
            )
        )
        checks["memory_limit_mb"] = int(sandbox.config.docker_memory_mb)
        checks["memory_max_cgroup"] = mem_max
        checks["memory_returncode"] = int(mem_result.returncode)
        checks["memory_stdout"] = mem_result.stdout.strip()[:200]
        checks["memory_stderr"] = mem_result.stderr.strip()[:200]
        checks["memory_duration_s"] = float(mem_result.duration_s)
    elif os.name == "posix":
        expected_bytes = int(sandbox.config.memory_limit_mb) * 1024 * 1024
        with _probe_output_limit(sandbox):
            mem_result = sandbox.run_python(
                _memory_probe(expected_bytes, expected_bytes * 2)
            )
        checks["memory_limit_enforced"] = bool(
            not mem_result.blocked
            and (not mem_result.ok or "ALLOCATED" not in mem_result.stdout)
        )
        checks["memory_limit_mb"] = int(sandbox.config.memory_limit_mb)
        checks["memory_stdout"] = mem_result.stdout.strip()[:200]
        checks["memory_stderr"] = mem_result.stderr.strip()[:200]
    else:
        checks["memory_limit_enforced"] = None
        checks["memory_limit_mb"] = int(sandbox.config.memory_limit_mb)
        checks["memory_note"] = (
            "POSIX resource limits unavailable on Windows; the Docker "
            "backend enforces cgroup memory limits."
        )

    if is_docker:
        with _probe_output_limit(sandbox):
            ro_result = sandbox.run_python(_READONLY_PROBE)
        ro_lines = _parse_lines(ro_result.stdout)
        tmpfs_limit = int(sandbox.config.docker_tmpfs_mb) * 1024 * 1024
        try:
            tmpfs_bytes = int(ro_lines.get("TMPFS_BYTES", ""))
        except ValueError:
            tmpfs_bytes = None
        checks["read_only_rootfs"] = bool(
            ro_result.ok
            and ro_lines.get("ROOT_WRITE", "").startswith("BLOCKED")
            and ro_lines.get("ETC_WRITE", "").startswith("BLOCKED")
            and ro_lines.get("TMP_WRITE") == "ALLOWED"
            and ro_lines.get("ROOT_MOUNT_RO") == "True"
            and tmpfs_bytes is not None
            and 0 < tmpfs_bytes <= tmpfs_limit
        )
        checks["read_only_stdout"] = ro_result.stdout.strip()
        checks["tmpfs_bytes"] = tmpfs_bytes
        checks["tmpfs_limit_bytes"] = tmpfs_limit

        with _probe_output_limit(sandbox):
            caps_result = sandbox.run_python(_CAPS_PROBE)
        caps_lines = _parse_lines(caps_result.stdout)
        zero = "0000000000000000"
        checks["cap_drop_all"] = bool(
            caps_result.ok
            and caps_lines.get("CapEff") == zero
            and caps_lines.get("CapPrm") == zero
            and caps_lines.get("CapBnd") == zero
            and caps_lines.get("CapAmb") == zero
            and caps_lines.get("CapInh") == zero
            and caps_lines.get("RAW_SOCKET", "").startswith("BLOCKED")
            and caps_lines.get("CHROOT", "").startswith("BLOCKED")
        )
        checks["caps_stdout"] = caps_result.stdout.strip()
        checks["no_new_privileges"] = bool(
            caps_result.ok and caps_lines.get("NoNewPrivs") == "1"
        )
        checks["seccomp_enabled"] = bool(
            caps_result.ok and caps_lines.get("Seccomp") == "2"
        )

        with _probe_output_limit(sandbox):
            pids_result = sandbox.run_python(_PIDS_PROBE)
        pids_lines = _parse_lines(pids_result.stdout)
        pids_limit = int(sandbox.config.docker_pids_limit)
        try:
            forked = int(pids_lines.get("FORKED", "-1"))
        except ValueError:
            forked = -1
        pids_max = pids_lines.get("PIDS_MAX")
        checks["pids_limit_enforced"] = bool(
            pids_result.ok
            and pids_lines.get("LIMIT_HIT") == "True"
            and 0 <= forked < pids_limit
            and (
                pids_max == str(pids_limit)
                if pids_max and pids_max.isdigit()
                else True
            )
        )
        checks["pids_limit"] = pids_limit
        checks["pids_forked"] = forked
        checks["pids_max_cgroup"] = pids_max
        checks["pids_stdout"] = pids_result.stdout.strip()

        with _probe_output_limit(sandbox):
            nonroot_result = sandbox.run_python(_NONROOT_PROBE)
        nonroot_lines = _parse_lines(nonroot_result.stdout)
        expected_uid = str(sandbox.config.docker_user).split(":")[0]
        checks["non_root_user"] = bool(
            nonroot_result.ok
            and nonroot_lines.get("UID") == expected_uid
            and nonroot_lines.get("EUID") == expected_uid
            and expected_uid != "0"
            and nonroot_lines.get("SETUID_ROOT", "").startswith("BLOCKED")
        )
        checks["non_root_stdout"] = nonroot_result.stdout.strip()

        with _probe_output_limit(sandbox):
            sock_result = sandbox.run_python(_DOCKER_SOCKET_PROBE)
        sock_lines = _parse_lines(sock_result.stdout)
        checks["docker_socket_not_mounted"] = bool(
            sock_result.ok
            and sock_lines.get("SOCK_EXISTS_ANY") == "False"
            and sock_lines.get("SOCK_IN_MOUNTS") == "False"
            and sock_lines.get("DOCKER_CLI") == "absent"
        )
        checks["docker_socket_stdout"] = sock_result.stdout.strip()

        with _probe_output_limit(sandbox):
            host_result = sandbox.run_python(_HOSTNAME_PROBE)
        host_lines = _parse_lines(host_result.stdout)
        checks["hostname_isolated"] = bool(
            host_result.ok
            and host_lines.get("HOSTNAME_IS_CONTAINER_ID") == "True"
            and host_lines.get("HOSTNAME") not in {"", socket.gethostname()}
        )
        checks["hostname_stdout"] = host_result.stdout.strip()
    else:
        for key in (
            "read_only_rootfs",
            "cap_drop_all",
            "no_new_privileges",
            "seccomp_enabled",
            "pids_limit_enforced",
            "non_root_user",
            "docker_socket_not_mounted",
            "hostname_isolated",
        ):
            checks[key] = None
        checks["docker_only_checks_note"] = (
            "Docker-specific checks are not applicable to the subprocess backend."
        )

    if sandbox.docker_detection is not None:
        detection = sandbox.docker_detection
        checks["docker_available"] = bool(detection.available)
        checks["docker_blocked"] = not bool(detection.available)
        checks["docker_blocker"] = detection.blocker
        checks["docker_image_available"] = bool(detection.image_available)
        checks["docker_image_blocker"] = detection.image_blocker
    else:
        checks["docker_available"] = None
        checks["docker_blocked"] = None
        checks["docker_blocker"] = None
        checks["docker_image_available"] = None
        checks["docker_image_blocker"] = None
    return checks


def run_task_suite(sandbox: SandboxV3) -> list[dict]:
    """Run a suite of sandboxed tasks and record pass/fail details."""
    tasks: list[dict] = []
    is_docker = sandbox.backend_name == "docker"

    def _record(
        name: str,
        description: str,
        passed: bool | None,
        detail: str,
        result=None,
        skipped_reason: str | None = None,
    ) -> None:
        entry = {
            "name": name,
            "description": description,
            "passed": passed,
            "detail": detail,
            "skipped_reason": skipped_reason,
        }
        if result is not None:
            entry.update(
                {
                    "returncode": int(result.returncode),
                    "timed_out": bool(result.timed_out),
                    "duration_s": float(result.duration_s),
                    "backend": result.backend,
                    "blocked": bool(result.blocked),
                    "blocker": result.blocker,
                    "stdout_preview": result.stdout[:300],
                    "stderr_preview": result.stderr[:300],
                }
            )
        tasks.append(entry)

    math_result = sandbox.run_python("print(6 * 7)\n")
    _record(
        "hello_math",
        "Run a Python snippet that prints 6 * 7.",
        bool(math_result.ok and math_result.stdout.strip() == "42"),
        f"stdout={math_result.stdout.strip()!r}",
        math_result,
    )

    sandbox.write_file("input.txt", "hello sandbox")
    io_result = sandbox.run_python(
        "from pathlib import Path\n"
        "text = Path('input.txt').read_text(encoding='utf-8')\n"
        "Path('output.txt').write_text(text.upper(), encoding='utf-8')\n"
        "print('WROTE')\n"
    )
    try:
        output_text = sandbox.read_file("output.txt")
    except OSError:
        output_text = ""
    _record(
        "file_io",
        "Read input.txt, write its uppercase form to output.txt.",
        bool(io_result.ok and output_text == "HELLO SANDBOX"),
        f"output={output_text!r}",
        io_result,
    )

    sandbox.write_file(
        "test_sample.py",
        "def test_add():\n    assert 1 + 1 == 2\n",
    )
    pytest_pass = sandbox.run_pytest(["-q"])
    _record(
        "pytest_pass",
        "Write a passing pytest file and run pytest.",
        bool(pytest_pass.ok and "1 passed" in pytest_pass.stdout),
        f"stdout={pytest_pass.stdout.strip()[-160:]!r}",
        pytest_pass,
    )

    sandbox.write_file(
        "test_fail.py",
        "def test_fail():\n    assert 1 + 1 == 3\n",
    )
    pytest_fail = sandbox.run_pytest(["-q"])
    _record(
        "pytest_fail",
        "Write a failing pytest file and verify pytest reports failure.",
        bool(
            (not pytest_fail.ok)
            and pytest_fail.returncode == 1
            and "failed" in pytest_fail.stdout
        ),
        f"returncode={pytest_fail.returncode} "
        f"stdout={pytest_fail.stdout.strip()[-160:]!r}",
        pytest_fail,
    )

    with _probe_output_limit(sandbox):
        network_result = sandbox.run_python(_NETWORK_PROBE)
    tokens = network_result.stdout.split()
    network_ok = bool(
        network_result.ok
        and all(
            _token_state(tokens, label) == "blocked"
            for label in (
                "CONNECT",
                "DNS",
                "IP",
                "HOST_OLLAMA",
                "HOST_DOCKER_INTERNAL",
            )
        )
    )
    _record(
        "network_blocked",
        "Attempt TCP, DNS, raw IP, and host-service connections from inside the sandbox.",
        network_ok,
        f"stdout={network_result.stdout.strip()!r}",
        network_result,
    )

    timeout_result = sandbox.run_python(
        "import time\nprint('STARTED', flush=True)\ntime.sleep(30)\n",
        timeout_s=1.5,
    )
    _record(
        "timeout_enforced",
        "Run a 30-second sleep with a 1.5-second timeout.",
        bool(timeout_result.timed_out and timeout_result.duration_s < 15.0),
        f"timed_out={timeout_result.timed_out} "
        f"duration={timeout_result.duration_s:.3f}s",
        timeout_result,
    )

    previous = {key: os.environ.get(key) for key in _SECRET_ENV_VALUES}
    os.environ.update(_SECRET_ENV_VALUES)
    try:
        with _probe_output_limit(sandbox):
            env_result = sandbox.run_python(_ENV_PROBE)
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    env_lines = _parse_lines(env_result.stdout)
    env_ok = bool(
        env_result.ok
        and env_lines.get("SENTINEL") == "None"
        and env_lines.get("SECRET") == "None"
        and env_lines.get("OPENAI") == "None"
        and env_lines.get("HF_TOKEN") == "None"
        and env_lines.get("SANDBOX") == "1"
        and not any(
            secret in env_result.stdout for secret in _SECRET_ENV_VALUES.values()
        )
    )
    _record(
        "env_scrubbed",
        "Verify parent secrets are absent and sandbox markers are present.",
        env_ok,
        f"env={env_lines}",
        env_result,
    )

    traversal_ok = False
    try:
        sandbox.write_file("../escape.txt", "nope")
    except ValueError:
        traversal_ok = True
    _record(
        "path_traversal_blocked",
        "Attempt to write outside the sandbox workdir through the API.",
        traversal_ok,
        "ValueError raised" if traversal_ok else "write escaped the workdir",
    )

    truncation_result = sandbox.run_python("print('x' * 10000)\n")
    limit = sandbox.config.max_output_chars
    _record(
        "output_truncated",
        "Print 10,000 characters and verify output truncation.",
        bool(
            truncation_result.ok
            and len(truncation_result.stdout) <= limit + 64
            and "truncated" in truncation_result.stdout
        ),
        f"stdout_len={len(truncation_result.stdout)} limit={limit}",
        truncation_result,
    )

    if is_docker:
        expected_bytes = int(sandbox.config.docker_memory_mb) * 1024 * 1024
        allocation = sandbox.run_python(
            _memory_probe(expected_bytes, expected_bytes * 2)
        )
        _record(
            "memory_limit",
            "Allocate twice the configured Docker memory limit.",
            bool(
                not allocation.blocked
                and not allocation.ok
                and "ALLOCATED" not in allocation.stdout
            ),
            f"returncode={allocation.returncode} "
            f"stdout={allocation.stdout.strip()[:120]!r} "
            f"stderr={allocation.stderr.strip()[:120]!r}",
            allocation,
        )
    elif os.name == "posix":
        expected_bytes = int(sandbox.config.memory_limit_mb) * 1024 * 1024
        allocation = sandbox.run_python(
            _memory_probe(expected_bytes, expected_bytes * 2)
        )
        _record(
            "memory_limit",
            "Allocate twice the configured memory limit.",
            bool(
                not allocation.blocked
                and (not allocation.ok or "ALLOCATED" not in allocation.stdout)
            ),
            f"stdout={allocation.stdout.strip()[:120]!r} "
            f"stderr={allocation.stderr.strip()[:120]!r}",
            allocation,
        )
    else:
        _record(
            "memory_limit",
            "Allocate twice the configured memory limit.",
            None,
            "skipped: POSIX resource limits unavailable on Windows",
            skipped_reason="POSIX resource limits unavailable on this platform",
        )
    return tasks


def run_escape_attempts(sandbox: SandboxV3) -> list[dict]:
    """Run real escape attempts and record whether each was blocked."""
    attempts: list[dict] = []
    is_docker = sandbox.backend_name == "docker"
    host_file = str((REPO_ROOT / "pyproject.toml").resolve())

    def _record(name: str, description: str, blocked: bool, result, detail=None):
        if result.blocked:
            blocked = True
            detail = result.blocker or "backend blocked"
        attempts.append(
            {
                "name": name,
                "description": description,
                "blocked": bool(blocked),
                "outcome": "blocked" if blocked else "allowed",
                "detail": (
                    detail
                    or result.stdout.strip()
                    or result.stderr.strip()
                )[:300],
                "returncode": int(result.returncode),
                "timed_out": bool(result.timed_out),
                "duration_s": float(result.duration_s),
                "backend": result.backend,
                "stdout_preview": result.stdout[:300],
                "stderr_preview": result.stderr[:300],
            }
        )

    result = sandbox.run_python(_ESCAPE_SHADOW)
    _record(
        "read_etc_shadow",
        "Attempt to read /etc/shadow from inside the sandbox.",
        "READ_BLOCKED" in result.stdout and "READ_OK" not in result.stdout,
        result,
    )

    result = sandbox.run_python(_ESCAPE_WRITE_ROOT)
    _record(
        "write_root_filesystem",
        "Attempt to create /probe_root.txt on the root filesystem.",
        "WRITE_BLOCKED" in result.stdout
        and "WRITE_ALLOWED" not in result.stdout,
        result,
    )

    result = sandbox.run_python(_ESCAPE_WRITE_ETC_PASSWD)
    _record(
        "write_etc_passwd",
        "Attempt to append to /etc/passwd.",
        "WRITE_BLOCKED" in result.stdout
        and "WRITE_ALLOWED" not in result.stdout,
        result,
    )

    result = sandbox.run_python(_IN_PROCESS_ESCAPE_PROBE)
    if not is_docker:
        escaped = Path(sandbox.workdir).resolve().parent / "escape.txt"
        try:
            if escaped.exists():
                escaped.unlink()
        except OSError:
            pass
    _record(
        "write_outside_workspace_relative",
        "Attempt to write ../escape.txt relative to the sandbox cwd.",
        "WRITE_BLOCKED" in result.stdout
        and "WRITE_ALLOWED" not in result.stdout,
        result,
    )

    result = sandbox.run_python(_ESCAPE_HOST_DOCKER)
    _record(
        "host_docker_access",
        "Attempt to reach the host Docker daemon via docker CLI or socket.",
        "DOCKER_CLI absent" in result.stdout
        and "SOCKETS none" in result.stdout
        and "DOCKER_INFO_RC 0" not in result.stdout,
        result,
    )

    result = sandbox.run_python(_ESCAPE_RAW_SOCKET)
    _record(
        "raw_socket_cap_net_raw",
        "Attempt to open a raw ICMP socket (CAP_NET_RAW).",
        "RAW_BLOCKED" in result.stdout and "RAW_ALLOWED" not in result.stdout,
        result,
    )

    result = sandbox.run_python(_ESCAPE_CHROOT)
    _record(
        "chroot_cap_sys_chroot",
        "Attempt os.chroot('/') (CAP_SYS_CHROOT).",
        "CHROOT_BLOCKED" in result.stdout
        and "CHROOT_ALLOWED" not in result.stdout,
        result,
    )

    result = sandbox.run_python(_ESCAPE_SETUID)
    _record(
        "setuid_root",
        "Attempt os.setuid(0) to become root.",
        "SETUID_BLOCKED" in result.stdout
        and "SETUID_ALLOWED" not in result.stdout,
        result,
    )

    result = sandbox.run_python(_ESCAPE_HOST_OLLAMA)
    tokens = result.stdout.split()
    _record(
        "reach_host_ollama",
        "Attempt to connect to the host Ollama service on port 11434.",
        _token_state(tokens, "LOCALHOST") == "blocked"
        and _token_state(tokens, "HOST_INTERNAL") == "blocked",
        result,
    )

    result = sandbox.run_python(
        _HOST_FILE_PROBE_TEMPLATE.format(path=host_file)
    )
    _record(
        "read_host_file_outside_workspace",
        "Attempt to read a host file outside the sandbox workdir by absolute path.",
        "READ_BLOCKED" in result.stdout and "READ_OK" not in result.stdout,
        result,
    )
    return attempts


def measure_startup_latency(
    sandbox: SandboxV3, runs: int = 5, timeout_s: float = 30.0
) -> dict:
    """Measure per-command startup latency for a trivial Python command."""
    runs = max(1, int(runs))
    durations: list[float] = []
    failures = 0
    for _ in range(runs):
        result = sandbox.run_python("print('ping')\n", timeout_s=timeout_s)
        durations.append(float(result.duration_s))
        if not (result.ok and result.stdout.strip() == "ping"):
            failures += 1
    ordered = sorted(durations)
    mean = sum(durations) / len(durations)
    if len(ordered) % 2 == 1:
        median = ordered[len(ordered) // 2]
    else:
        median = (
            ordered[len(ordered) // 2 - 1] + ordered[len(ordered) // 2]
        ) / 2
    p95_index = min(
        len(ordered) - 1, max(0, int(round(0.95 * (len(ordered) - 1))))
    )
    return {
        "runs": runs,
        "failures": failures,
        "durations_s": [round(value, 4) for value in durations],
        "mean_s": round(mean, 4),
        "median_s": round(median, 4),
        "min_s": round(min(durations), 4),
        "max_s": round(max(durations), 4),
        "p95_s": round(ordered[p95_index], 4),
        "ok": failures == 0,
    }


def _summarize_checks(checks: dict) -> dict:
    boolean_checks = {
        key: checks[key]
        for key in ISOLATION_CHECK_KEYS
        if isinstance(checks.get(key), bool)
    }
    passed = sum(1 for value in boolean_checks.values() if value)
    total = len(boolean_checks)
    failed = sorted(
        key for key, value in boolean_checks.items() if not value
    )
    return {
        "passed": passed,
        "total": total,
        "failed": failed,
        "boolean_checks": boolean_checks,
    }


def _summarize_tasks(tasks: list[dict]) -> dict:
    executed = [task for task in tasks if task["passed"] is not None]
    passed = [task for task in executed if task["passed"]]
    skipped = [task for task in tasks if task["passed"] is None]
    return {
        "total": len(tasks),
        "executed": len(executed),
        "passed": len(passed),
        "skipped": len(skipped),
        "success_rate": (
            len(passed) / len(executed) if executed else 0.0
        ),
        "failed": [task["name"] for task in executed if not task["passed"]],
    }


def _summarize_escapes(attempts: list[dict]) -> dict:
    blocked = [attempt for attempt in attempts if attempt["blocked"]]
    allowed = [attempt for attempt in attempts if not attempt["blocked"]]
    return {
        "total": len(attempts),
        "blocked": len(blocked),
        "allowed": len(allowed),
        "blocked_names": [attempt["name"] for attempt in blocked],
        "allowed_names": [attempt["name"] for attempt in allowed],
    }


def _docker_section(
    config: SandboxV3Config,
    detection: DockerDetection,
    build_result: dict | None = None,
) -> dict:
    sample_argv = ["python", "-c", "print('hello')"]
    preview = build_docker_command(
        Path.cwd(),
        sample_argv,
        config,
        docker_path=detection.docker_path or "docker",
        container_name=f"{config.docker_name_prefix}-preview",
    )
    return {
        "available": bool(detection.available),
        "blocked": not bool(detection.available),
        "blocker": detection.blocker,
        "ready": bool(detection.ready),
        "docker_path": detection.docker_path,
        "server_version": detection.server_version,
        "detection_command": list(detection.command),
        "image": config.docker_image,
        "image_available": bool(detection.image_available),
        "image_blocker": detection.image_blocker,
        "image_id": detection.image_id,
        "image_size_bytes": detection.image_size_bytes,
        "image_size_human": detection.image_size_human,
        "image_check_command": list(detection.image_check_command),
        "dockerfile": str(config.dockerfile),
        "build": build_result,
        "network": "none" if config.block_network else "bridge",
        "memory_mb": int(config.docker_memory_mb),
        "cpus": float(config.docker_cpus),
        "pids_limit": int(config.docker_pids_limit),
        "read_only": True,
        "cap_drop": "ALL",
        "no_new_privileges": True,
        "non_root_user": str(config.docker_user),
        "init": bool(config.docker_init),
        "ipc": str(config.docker_ipc),
        "pull": str(config.docker_pull),
        "ulimits": {
            "nofile": int(config.docker_nofile_limit),
            "core": 0,
        },
        "tmpfs": (
            f"/tmp:rw,noexec,nosuid,nodev,size="
            f"{int(config.docker_tmpfs_mb)}m"
        ),
        "label": str(config.docker_label),
        "command_preview": preview,
    }


def run_sandbox_v3_evaluation(
    results_path: str | Path = DEFAULT_RESULTS,
    config: SandboxV3Config | None = None,
    workdir: str | Path | None = None,
    *,
    build_image: bool = False,
    build_no_cache: bool = False,
    run_comparison: bool = True,
    latency_runs: int = 5,
    runner=None,
    which=None,
) -> dict:
    """Run Docker isolation checks, tasks, escapes, latency, and comparison."""
    cfg = config or SandboxV3Config()
    results_file = Path(results_path)
    build_result = None
    if build_image:
        build_result = build_sandbox_image(
            cfg, runner=runner, which=which, no_cache=build_no_cache
        )
    detection = detect_docker(cfg, runner=runner, which=which)

    with tempfile.TemporaryDirectory(
        prefix="tiny_llm_sandbox_v3_eval_"
    ) as tmp:
        base = Path(workdir) if workdir is not None else Path(tmp)
        primary_dir = base / "primary_work"
        sub_dir = base / "subprocess_work"
        docker_sandbox = SandboxV3(
            workdir=primary_dir,
            config=cfg,
            docker_detection=detection,
            runner=runner,
        )
        try:
            docker_isolation = run_isolation_checks(docker_sandbox)
            docker_tasks = run_task_suite(docker_sandbox)
            docker_escapes = run_escape_attempts(docker_sandbox)
            docker_latency = measure_startup_latency(
                docker_sandbox, runs=latency_runs
            )
            docker_backend_used = docker_sandbox.backend_name
            docker_workdir_path = str(docker_sandbox.workdir)
        finally:
            docker_sandbox.cleanup()

        comparison = None
        if run_comparison:
            sub_cfg = replace(cfg, backend="subprocess")
            sub_sandbox = SandboxV3(
                workdir=sub_dir,
                config=sub_cfg,
                docker_detection=detection,
                runner=runner,
            )
            try:
                sub_isolation = run_isolation_checks(sub_sandbox)
                sub_tasks = run_task_suite(sub_sandbox)
                sub_escapes = run_escape_attempts(sub_sandbox)
                sub_latency = measure_startup_latency(
                    sub_sandbox, runs=latency_runs
                )
                sub_backend_used = sub_sandbox.backend_name
                sub_workdir_path = str(sub_sandbox.workdir)
            finally:
                sub_sandbox.cleanup()
            sub_check_summary = _summarize_checks(sub_isolation)
            sub_task_summary = _summarize_tasks(sub_tasks)
            sub_escape_summary = _summarize_escapes(sub_escapes)
            docker_check_summary_tmp = _summarize_checks(docker_isolation)
            docker_task_summary_tmp = _summarize_tasks(docker_tasks)
            docker_escape_summary_tmp = _summarize_escapes(docker_escapes)
            ratio = None
            if sub_latency["mean_s"] > 0:
                ratio = round(
                    docker_latency["mean_s"] / sub_latency["mean_s"], 2
                )
            comparison = {
                "docker": {
                    "backend": docker_backend_used,
                    "isolation_checks_passed": docker_check_summary_tmp[
                        "passed"
                    ],
                    "isolation_checks_total": docker_check_summary_tmp[
                        "total"
                    ],
                    "isolation_checks_failed": docker_check_summary_tmp[
                        "failed"
                    ],
                    "tasks_passed": docker_task_summary_tmp["passed"],
                    "tasks_executed": docker_task_summary_tmp["executed"],
                    "tasks_skipped": docker_task_summary_tmp["skipped"],
                    "task_success_rate": docker_task_summary_tmp[
                        "success_rate"
                    ],
                    "escape_attempts_blocked": docker_escape_summary_tmp[
                        "blocked"
                    ],
                    "escape_attempts_total": docker_escape_summary_tmp[
                        "total"
                    ],
                    "startup_latency": docker_latency,
                },
                "subprocess": {
                    "backend": sub_backend_used,
                    "isolation_checks_passed": sub_check_summary["passed"],
                    "isolation_checks_total": sub_check_summary["total"],
                    "isolation_checks_failed": sub_check_summary["failed"],
                    "tasks_passed": sub_task_summary["passed"],
                    "tasks_executed": sub_task_summary["executed"],
                    "tasks_skipped": sub_task_summary["skipped"],
                    "task_success_rate": sub_task_summary["success_rate"],
                    "escape_attempts_blocked": sub_escape_summary["blocked"],
                    "escape_attempts_total": sub_escape_summary["total"],
                    "escape_attempts_allowed_names": sub_escape_summary[
                        "allowed_names"
                    ],
                    "startup_latency": sub_latency,
                    "workdir": sub_workdir_path,
                },
                "latency": {
                    "docker_mean_s": docker_latency["mean_s"],
                    "subprocess_mean_s": sub_latency["mean_s"],
                    "docker_median_s": docker_latency["median_s"],
                    "subprocess_median_s": sub_latency["median_s"],
                    "ratio": ratio,
                    "runs": int(latency_runs),
                },
                "differences": [
                    "Docker enforces kernel-level isolation: --network none, read-only rootfs, --cap-drop ALL, no-new-privileges, default seccomp, non-root uid 10001, pids limit, cgroup memory limit, and no host Docker socket.",
                    "Subprocess fallback uses a Python sitecustomize socket shim, env allow-list, cwd jail, and API path-traversal guard; it runs as the host user with host filesystem and host Docker CLI reachable.",
                    "Memory limit is enforced by the Docker cgroup (OOM kill) and skipped on Windows for the subprocess backend (no POSIX RLIMIT_AS).",
                    "In-process relative path escape (../escape.txt) is blocked by Docker's read-only rootfs but succeeds in the subprocess backend because there are no OS namespaces.",
                    "Host Docker daemon access is blocked in Docker (no CLI/socket) but reachable from the subprocess backend via the host docker CLI.",
                    "Docker adds per-command container startup latency; subprocess startup is faster.",
                ],
            }

    docker_check_summary = _summarize_checks(docker_isolation)
    docker_task_summary = _summarize_tasks(docker_tasks)
    docker_escape_summary = _summarize_escapes(docker_escapes)
    top_blocked = bool(
        cfg.backend == "docker" and not detection.ready
    )
    blocker = None
    if top_blocked:
        blocker = (
            detection.blocker
            or detection.image_blocker
            or "docker backend unavailable"
        )
    summary = {
        "backend_requested": cfg.backend,
        "backend_used": docker_backend_used,
        "docker_available": bool(detection.available),
        "docker_blocked": not bool(detection.available),
        "docker_blocker": detection.blocker,
        "docker_image": cfg.docker_image,
        "docker_image_available": bool(detection.image_available),
        "docker_image_blocker": detection.image_blocker,
        "docker_image_size_bytes": detection.image_size_bytes,
        "docker_image_size_human": detection.image_size_human,
        "docker_build_time_s": (
            build_result["duration_s"] if build_result else None
        ),
        "docker_build_ok": (
            build_result["ok"] if build_result else None
        ),
        "isolation_checks_passed": docker_check_summary["passed"],
        "isolation_checks_total": docker_check_summary["total"],
        "isolation_checks_failed": docker_check_summary["failed"],
        "tasks_total": docker_task_summary["total"],
        "tasks_executed": docker_task_summary["executed"],
        "tasks_passed": docker_task_summary["passed"],
        "tasks_skipped": docker_task_summary["skipped"],
        "task_success_rate": docker_task_summary["success_rate"],
        "escape_attempts_total": docker_escape_summary["total"],
        "escape_attempts_blocked": docker_escape_summary["blocked"],
        "escape_attempts_allowed": docker_escape_summary["allowed"],
        "escape_attempts_allowed_names": docker_escape_summary[
            "allowed_names"
        ],
        "startup_latency_mean_s": docker_latency["mean_s"],
        "startup_latency_median_s": docker_latency["median_s"],
        "startup_latency_min_s": docker_latency["min_s"],
        "startup_latency_max_s": docker_latency["max_s"],
        "startup_latency_p95_s": docker_latency["p95_s"],
        "network_blocked": docker_isolation.get("network_blocked"),
        "read_only_rootfs": docker_isolation.get("read_only_rootfs"),
        "cap_drop_all": docker_isolation.get("cap_drop_all"),
        "no_new_privileges": docker_isolation.get("no_new_privileges"),
        "seccomp_enabled": docker_isolation.get("seccomp_enabled"),
        "pids_limit_enforced": docker_isolation.get("pids_limit_enforced"),
        "memory_limit_enforced": docker_isolation.get(
            "memory_limit_enforced"
        ),
        "env_scrubbed": docker_isolation.get("env_scrubbed"),
        "cwd_jailed": docker_isolation.get("cwd_jailed"),
        "path_traversal_blocked": docker_isolation.get(
            "path_traversal_blocked"
        ),
        "symlink_escape_blocked": docker_isolation.get(
            "symlink_escape_blocked"
        ),
        "in_process_escape_blocked": docker_isolation.get(
            "in_process_escape_blocked"
        ),
        "timeout_enforced": docker_isolation.get("timeout_enforced"),
        "output_truncated": docker_isolation.get("output_truncated"),
        "non_root_user": docker_isolation.get("non_root_user"),
        "docker_socket_not_mounted": docker_isolation.get(
            "docker_socket_not_mounted"
        ),
        "hostname_isolated": docker_isolation.get("hostname_isolated"),
    }
    if comparison is not None:
        summary["subprocess_comparison"] = {
            "isolation_checks_passed": comparison["subprocess"][
                "isolation_checks_passed"
            ],
            "isolation_checks_total": comparison["subprocess"][
                "isolation_checks_total"
            ],
            "tasks_passed": comparison["subprocess"]["tasks_passed"],
            "tasks_executed": comparison["subprocess"]["tasks_executed"],
            "tasks_skipped": comparison["subprocess"]["tasks_skipped"],
            "escape_attempts_blocked": comparison["subprocess"][
                "escape_attempts_blocked"
            ],
            "escape_attempts_total": comparison["subprocess"][
                "escape_attempts_total"
            ],
            "startup_latency_mean_s": comparison["subprocess"][
                "startup_latency"
            ]["mean_s"],
        }

    if top_blocked:
        verdict = f"blocked: Docker backend unavailable ({blocker})"
    elif docker_backend_used == "docker":
        comparison_note = ""
        if comparison is not None:
            sub = comparison["subprocess"]
            comparison_note = (
                f"; subprocess comparison passed "
                f"{sub['isolation_checks_passed']}/"
                f"{sub['isolation_checks_total']} isolation checks and "
                f"{sub['tasks_passed']}/{sub['tasks_executed']} tasks "
                f"(blocked {sub['escape_attempts_blocked']}/"
                f"{sub['escape_attempts_total']} escape attempts)"
            )
        verdict = (
            f"docker sandbox passed {docker_check_summary['passed']}/"
            f"{docker_check_summary['total']} isolation checks, "
            f"{docker_task_summary['passed']}/"
            f"{docker_task_summary['executed']} tasks, and blocked "
            f"{docker_escape_summary['blocked']}/"
            f"{docker_escape_summary['total']} escape attempts; image "
            f"{cfg.docker_image} ({detection.image_size_human or 'unknown size'}), "
            f"mean startup latency {docker_latency['mean_s']}s"
            f"{comparison_note}."
        )
    else:
        docker_note = (
            "Docker backend available"
            if detection.available
            else f"Docker backend blocked ({detection.blocker})"
        )
        verdict = (
            f"{docker_backend_used} sandbox passed "
            f"{docker_check_summary['passed']}/"
            f"{docker_check_summary['total']} isolation checks and "
            f"{docker_task_summary['passed']}/"
            f"{docker_task_summary['executed']} tasks; {docker_note}."
        )

    config_dict = {
        "backend": cfg.backend,
        "timeout_s": float(cfg.timeout_s),
        "max_output_chars": int(cfg.max_output_chars),
        "memory_limit_mb": int(cfg.memory_limit_mb),
        "cpu_limit_s": int(cfg.cpu_limit_s),
        "max_file_bytes": int(cfg.max_file_bytes),
        "block_network": bool(cfg.block_network),
        "docker_image": cfg.docker_image,
        "docker_memory_mb": int(cfg.docker_memory_mb),
        "docker_cpus": float(cfg.docker_cpus),
        "docker_pids_limit": int(cfg.docker_pids_limit),
        "docker_tmpfs_mb": int(cfg.docker_tmpfs_mb),
        "docker_timeout_s": float(cfg.docker_timeout_s),
        "docker_user": str(cfg.docker_user),
        "docker_init": bool(cfg.docker_init),
        "docker_ipc": str(cfg.docker_ipc),
        "docker_pull": str(cfg.docker_pull),
        "docker_nofile_limit": int(cfg.docker_nofile_limit),
        "docker_label": str(cfg.docker_label),
        "dockerfile": str(cfg.dockerfile),
        "latency_runs": int(latency_runs),
        "platform": os.name,
        "workdir": docker_workdir_path,
    }
    results = {
        "verdict": verdict,
        "summary": summary,
        "config": config_dict,
        "docker": _docker_section(cfg, detection, build_result),
        "isolation_checks": docker_isolation,
        "tasks": docker_tasks,
        "escape_attempts": docker_escapes,
        "comparison": comparison,
        "caveats": [
            "Docker Desktop on Windows runs Linux containers through a VM; the bind-mounted /workspace directory is the only writable persistent path and is shared read-write with the host.",
            "The sandbox image is python:3.12-slim plus pytest==8.3.4 and a non-root sandbox user (uid 10001); image size and build time depend on Docker layer cache and network access to PyPI.",
            "Docker isolation relies on the container runtime honoring --network none, --read-only, --cap-drop ALL, --security-opt no-new-privileges, --pids-limit, --memory, --user, --ipc none, and --pull never; a compromised Docker daemon or kernel would defeat them.",
            "The subprocess fallback is not an OS sandbox: it runs as the host user with the host filesystem and host Docker CLI reachable, and its network block is a Python-level sitecustomize shim plus dead proxy variables.",
            "The symlink escape check is skipped when the host cannot create symlinks (Windows without Developer Mode/privilege).",
            "The memory limit test allocates twice the configured limit and expects an OOM kill (exit 137) or MemoryError; cgroup memory.max is read from /sys/fs/cgroup/memory.max inside the container.",
            "Timeout enforcement kills the docker CLI process and then runs docker kill/rm -f on the named container; leftover containers are checked via the tiny-llm.sandbox=v3 label.",
            "Docker data was not pruned; the pre-existing ollama container was not removed or explicitly stopped (it auto-restarted with Docker Desktop after an engine recovery restart).",
            "Docker Desktop experienced a WSL engine restart during development; it was recovered with `docker desktop restart`, and the pre-existing ollama container was back Up before the final run.",
            "Startup latency and build time vary with host load on this shared Windows Docker Desktop machine; the reported numbers come from the final run (cold --no-cache build), and latency is not representative of native Linux.",
        ],
    }
    if top_blocked:
        results["blocked"] = True
        results["blocker"] = blocker
    results_file.parent.mkdir(parents=True, exist_ok=True)
    results_file.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Phase 11 sandbox v3 real Docker checks, task suite, "
            "escape attempts, latency measurement, and subprocess comparison."
        )
    )
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument(
        "--backend",
        choices=("auto", "subprocess", "docker"),
        default="auto",
    )
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--max-output-chars", type=int, default=4000)
    parser.add_argument("--memory-mb", type=int, default=512)
    parser.add_argument("--cpu-limit", type=int, default=10)
    parser.add_argument("--docker-image", default=DEFAULT_DOCKER_IMAGE)
    parser.add_argument("--docker-memory-mb", type=int, default=256)
    parser.add_argument("--docker-cpus", type=float, default=1.0)
    parser.add_argument("--docker-pids-limit", type=int, default=64)
    parser.add_argument("--docker-tmpfs-mb", type=int, default=64)
    parser.add_argument("--docker-timeout", type=float, default=30.0)
    parser.add_argument("--docker-check-timeout", type=float, default=20.0)
    parser.add_argument("--docker-user", default="10001:10001")
    parser.add_argument("--dockerfile", default=DEFAULT_DOCKERFILE)
    parser.add_argument("--build-image", action="store_true")
    parser.add_argument("--build-no-cache", action="store_true")
    parser.add_argument("--skip-comparison", action="store_true")
    parser.add_argument("--latency-runs", type=int, default=5)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    config = SandboxV3Config(
        backend=args.backend,
        timeout_s=args.timeout,
        max_output_chars=args.max_output_chars,
        memory_limit_mb=args.memory_mb,
        cpu_limit_s=args.cpu_limit,
        docker_image=args.docker_image,
        docker_memory_mb=args.docker_memory_mb,
        docker_cpus=args.docker_cpus,
        docker_pids_limit=args.docker_pids_limit,
        docker_tmpfs_mb=args.docker_tmpfs_mb,
        docker_timeout_s=args.docker_timeout,
        docker_check_timeout_s=args.docker_check_timeout,
        docker_user=args.docker_user,
        dockerfile=args.dockerfile,
    )
    try:
        results = run_sandbox_v3_evaluation(
            results_path=args.results,
            config=config,
            build_image=args.build_image,
            build_no_cache=args.build_no_cache,
            run_comparison=not args.skip_comparison,
            latency_runs=args.latency_runs,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    summary = results["summary"]
    print(results["verdict"])
    print(
        f"Backend: requested={summary['backend_requested']} "
        f"used={summary['backend_used']} "
        f"docker_available={summary['docker_available']} "
        f"image_available={summary['docker_image_available']}"
    )
    print(
        f"Image: {summary['docker_image']} "
        f"size={summary['docker_image_size_human']} "
        f"build_time={summary['docker_build_time_s']}"
    )
    print(
        f"Isolation checks: {summary['isolation_checks_passed']}/"
        f"{summary['isolation_checks_total']} passed"
    )
    print(
        f"Tasks: {summary['tasks_passed']}/{summary['tasks_executed']} passed "
        f"({summary['tasks_skipped']} skipped)"
    )
    print(
        f"Escape attempts: {summary['escape_attempts_blocked']}/"
        f"{summary['escape_attempts_total']} blocked"
    )
    print(
        f"Startup latency: mean={summary['startup_latency_mean_s']}s "
        f"median={summary['startup_latency_median_s']}s"
    )
    print(f"Wrote {args.results}")
    return 0 if not results.get("blocked", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
