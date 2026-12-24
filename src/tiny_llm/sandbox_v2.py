"""Phase 10 sandbox v2: hardened execution sandbox with Docker and subprocess backends.

The sandbox runs untrusted Python snippets and commands in a temporary
working directory with a path-traversal guard, an allow-listed environment,
a wall-clock timeout, output truncation, a ``sitecustomize`` network block,
and POSIX ``resource`` limits for address space, CPU time, and file size.

An optional Docker backend runs commands with ``--network none``,
``--read-only``, ``--cap-drop ALL``, ``--security-opt no-new-privileges``,
memory/CPU/PID limits, and a size-limited ``/tmp`` tmpfs.  Docker is detected
at runtime; when the daemon is unavailable the report records
``blocked: true`` with the exact reason and the hardened subprocess fallback
is used in ``auto`` mode.

The CLI runs a small isolation-check battery and task suite, then writes
``reports/phase10_sandbox_results.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "DEFAULT_RESULTS",
    "DEFAULT_DOCKER_IMAGE",
    "SandboxV2Config",
    "SandboxV2Result",
    "DockerDetection",
    "detect_docker",
    "build_docker_command",
    "SubprocessBackend",
    "DockerBackend",
    "SandboxV2",
    "run_isolation_checks",
    "run_task_suite",
    "run_sandbox_v2_evaluation",
    "build_parser",
    "main",
]

DEFAULT_RESULTS = "reports/phase10_sandbox_results.json"
DEFAULT_DOCKER_IMAGE = "python:3.12-slim"

_SANDBOX_SITECUSTOMIZE = """\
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

_ALLOWED_ENV_KEYS = (
    "PATH",
    "LANG",
    "LC_ALL",
    "USER",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "OS",
    "TERM",
)

_SECRET_ENV_KEYS = (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "GITHUB_TOKEN",
    "GH_TOKEN",
)

_SKIP_DIRS = frozenset(
    {"_sandbox_site", "_sandbox_tmp", "_sandbox_home", "__pycache__", ".pytest_cache"}
)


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
class SandboxV2Config:
    """Limits and isolation settings for :class:`SandboxV2`."""

    backend: str = "auto"
    timeout_s: float = 30.0
    max_output_chars: int = 4000
    memory_limit_mb: int = 512
    cpu_limit_s: int = 10
    max_file_bytes: int = 8 * 1024 * 1024
    block_network: bool = True
    python_executable: str = sys.executable
    docker_image: str = DEFAULT_DOCKER_IMAGE
    docker_memory_mb: int = 512
    docker_cpus: float = 1.0
    docker_pids_limit: int = 64
    docker_tmpfs_mb: int = 64
    docker_timeout_s: float = 30.0
    docker_check_timeout_s: float = 5.0

    def __post_init__(self) -> None:
        if self.backend not in {"auto", "subprocess", "docker"}:
            raise ValueError(
                f"backend must be auto, subprocess, or docker, got {self.backend!r}"
            )
        if self.timeout_s <= 0:
            raise ValueError(f"timeout_s must be > 0, got {self.timeout_s}")
        if self.memory_limit_mb < 1:
            raise ValueError(
                f"memory_limit_mb must be >= 1, got {self.memory_limit_mb}"
            )
        if self.cpu_limit_s < 1:
            raise ValueError(f"cpu_limit_s must be >= 1, got {self.cpu_limit_s}")


@dataclass
class SandboxV2Result:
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
        }


@dataclass
class DockerDetection:
    """Result of probing the local Docker CLI and daemon."""

    available: bool
    docker_path: str | None
    server_version: str | None
    blocker: str | None
    command: list[str]

    def to_dict(self) -> dict:
        return {
            "available": bool(self.available),
            "docker_path": self.docker_path,
            "server_version": self.server_version,
            "blocker": self.blocker,
            "command": list(self.command),
        }


def detect_docker(
    config: SandboxV2Config | None = None,
    *,
    runner=None,
    which=None,
) -> DockerDetection:
    """Probe ``docker info`` and return availability plus an exact blocker."""
    cfg = config or SandboxV2Config()
    which_fn = which if which is not None else shutil.which
    run_fn = runner if runner is not None else subprocess.run
    docker_path = which_fn("docker")
    if not docker_path:
        return DockerDetection(
            available=False,
            docker_path=None,
            server_version=None,
            blocker="docker CLI not found on PATH",
            command=["docker", "info", "--format", "{{.ServerVersion}}"],
        )
    command = [str(docker_path), "info", "--format", "{{.ServerVersion}}"]
    try:
        completed = run_fn(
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
            blocker=(
                f"docker info timed out after {cfg.docker_check_timeout_s}s"
            ),
            command=command,
        )
    except OSError as exc:
        return DockerDetection(
            available=False,
            docker_path=str(docker_path),
            server_version=None,
            blocker=f"docker info failed to start: {exc}",
            command=command,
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
        )
    return DockerDetection(
        available=True,
        docker_path=str(docker_path),
        server_version=(completed.stdout or "").strip() or "unknown",
        blocker=None,
        command=command,
    )


def build_docker_command(
    workdir: str | Path,
    argv: list[str],
    config: SandboxV2Config | None = None,
    *,
    docker_path: str = "docker",
    container_cwd: str = "/workspace",
    interactive: bool = False,
) -> list[str]:
    """Build a hardened ``docker run`` command for one sandboxed call."""
    cfg = config or SandboxV2Config()
    if not argv:
        raise ValueError("argv must be non-empty")
    host_workdir = Path(workdir).resolve()
    command = [
        str(docker_path),
        "run",
        "--rm",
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
        f"/tmp:rw,noexec,nosuid,size={int(cfg.docker_tmpfs_mb)}m",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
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
        "TINY_LLM_SANDBOX=1",
        "-e",
        "TINY_LLM_SANDBOX_V2=1",
        "-e",
        "HOME=/tmp",
        "-e",
        "TMPDIR=/tmp",
    ]
    if interactive:
        command.append("-i")
    command.append(str(cfg.docker_image))
    command.extend(str(part) for part in argv)
    return command


class _JailedFilesystem:
    """Shared path-traversal guard and file helpers for both backends."""

    def __init__(self, workdir: str | Path | None) -> None:
        if workdir is None:
            self.workdir = Path(
                tempfile.mkdtemp(prefix="tiny_llm_sandbox_v2_")
            ).resolve()
            self._owns_dir = True
        else:
            self.workdir = Path(workdir).resolve()
            self.workdir.mkdir(parents=True, exist_ok=True)
            self._owns_dir = False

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

    def cleanup(self) -> None:
        if self._owns_dir:
            shutil.rmtree(self.workdir, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.cleanup()


class SubprocessBackend(_JailedFilesystem):
    """Hardened subprocess fallback with jail, env scrub, and limits."""

    name = "subprocess"

    def __init__(
        self,
        workdir: str | Path | None = None,
        config: SandboxV2Config | None = None,
    ) -> None:
        super().__init__(workdir)
        self.config = config or SandboxV2Config()
        self._site_dir = self.workdir / "_sandbox_site"
        self._tmp_dir = self.workdir / "_sandbox_tmp"
        self._home_dir = self.workdir / "_sandbox_home"
        self._tmp_dir.mkdir(parents=True, exist_ok=True)
        self._home_dir.mkdir(parents=True, exist_ok=True)
        if self.config.block_network:
            self._site_dir.mkdir(parents=True, exist_ok=True)
            (self._site_dir / "sitecustomize.py").write_text(
                _SANDBOX_SITECUSTOMIZE, encoding="utf-8"
            )
        self._script_counter = 0

    def _env(self) -> dict[str, str]:
        env = {
            key: os.environ[key]
            for key in _ALLOWED_ENV_KEYS
            if key in os.environ
        }
        python_path = [str(self.workdir)]
        if self.config.block_network:
            python_path.insert(0, str(self._site_dir))
        env["PYTHONPATH"] = os.pathsep.join(python_path)
        env["HOME"] = str(self._home_dir)
        env["USERPROFILE"] = str(self._home_dir)
        env["TMPDIR"] = str(self._tmp_dir)
        env["TEMP"] = str(self._tmp_dir)
        env["TMP"] = str(self._tmp_dir)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONHASHSEED"] = "0"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        env["TINY_LLM_SANDBOX"] = "1"
        env["TINY_LLM_SANDBOX_V2"] = "1"
        if self.config.block_network:
            env["HTTP_PROXY"] = "http://127.0.0.1:9"
            env["HTTPS_PROXY"] = "http://127.0.0.1:9"
            env["ALL_PROXY"] = "http://127.0.0.1:9"
            env["NO_PROXY"] = ""
        return env

    def _preexec(self):
        if os.name != "posix":
            return None
        config = self.config

        def _apply_limits() -> None:
            import resource

            memory_bytes = int(config.memory_limit_mb) * 1024 * 1024
            try:
                resource.setrlimit(
                    resource.RLIMIT_AS, (memory_bytes, memory_bytes)
                )
            except (ValueError, OSError):
                pass
            cpu_seconds = max(1, int(config.cpu_limit_s))
            try:
                resource.setrlimit(
                    resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds)
                )
            except (ValueError, OSError):
                pass
            try:
                resource.setrlimit(
                    resource.RLIMIT_FSIZE,
                    (int(config.max_file_bytes), int(config.max_file_bytes)),
                )
            except (ValueError, OSError):
                pass
            try:
                resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            except (ValueError, OSError):
                pass

        return _apply_limits

    def _isolation(self, timeout: float) -> dict:
        return {
            "backend": self.name,
            "cwd_jailed": True,
            "env_scrubbed": True,
            "network_blocked": bool(self.config.block_network),
            "resource_limits": os.name == "posix",
            "memory_limit_mb": int(self.config.memory_limit_mb),
            "cpu_limit_s": int(self.config.cpu_limit_s),
            "timeout_s": float(timeout),
        }

    @staticmethod
    def _kill_tree(proc: subprocess.Popen) -> None:
        if os.name == "posix":
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    proc.kill()
                except OSError:
                    pass
        else:
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    timeout=5,
                    shell=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass
            try:
                proc.kill()
            except OSError:
                pass

    def run_command(
        self,
        argv: list[str],
        cwd: str | Path | None = None,
        timeout_s: float | None = None,
        input_text: str | None = None,
    ) -> SandboxV2Result:
        if not argv:
            raise ValueError("argv must be non-empty")
        work_cwd = self._resolve(cwd) if cwd is not None else self.workdir
        timeout = self.config.timeout_s if timeout_s is None else float(timeout_s)
        command = [str(part) for part in argv]
        start = time.perf_counter()
        popen_kwargs: dict = {
            "cwd": str(work_cwd),
            "env": self._env(),
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "shell": False,
        }
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
            preexec = self._preexec()
            if preexec is not None:
                popen_kwargs["preexec_fn"] = preexec
        elif hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        try:
            proc = subprocess.Popen(command, **popen_kwargs)
        except OSError as exc:
            return SandboxV2Result(
                ok=False,
                returncode=-1,
                stdout="",
                stderr=str(exc),
                timed_out=False,
                duration_s=time.perf_counter() - start,
                backend=self.name,
                command=command,
                isolation=self._isolation(timeout),
            )
        try:
            stdout, stderr = proc.communicate(
                input=input_text, timeout=timeout
            )
        except subprocess.TimeoutExpired:
            self._kill_tree(proc)
            try:
                stdout, stderr = proc.communicate(timeout=5)
            except (subprocess.TimeoutExpired, OSError):
                stdout, stderr = "", ""
            return SandboxV2Result(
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
                isolation=self._isolation(timeout),
            )
        return SandboxV2Result(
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
            isolation=self._isolation(timeout),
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
    ) -> SandboxV2Result:
        script = self._write_script(code)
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
    ) -> SandboxV2Result:
        command = [
            self.config.python_executable,
            "-B",
            "-m",
            "pytest",
            *(args if args is not None else ["-q"]),
        ]
        return self.run_command(command, cwd=cwd, timeout_s=timeout_s)


class DockerBackend(_JailedFilesystem):
    """Optional Docker backend with a hardened ``docker run`` invocation."""

    name = "docker"

    def __init__(
        self,
        workdir: str | Path | None = None,
        config: SandboxV2Config | None = None,
        detection: DockerDetection | None = None,
    ) -> None:
        super().__init__(workdir)
        self.config = config or SandboxV2Config()
        self.detection = detection or detect_docker(self.config)
        self._script_counter = 0

    @property
    def available(self) -> bool:
        return bool(self.detection.available)

    def _blocked_result(
        self, command: list[str], timeout: float
    ) -> SandboxV2Result:
        blocker = self.detection.blocker or "docker daemon unavailable"
        return SandboxV2Result(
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
            isolation={
                "backend": self.name,
                "docker_available": False,
                "network_blocked": bool(self.config.block_network),
                "timeout_s": float(timeout),
            },
        )

    def _container_cwd(self, cwd: str | Path | None) -> str:
        if cwd is None:
            return "/workspace"
        resolved = self._resolve(cwd)
        relative = resolved.relative_to(self.workdir)
        if str(relative) in {"", "."}:
            return "/workspace"
        return "/workspace/" + relative.as_posix()

    def run_command(
        self,
        argv: list[str],
        cwd: str | Path | None = None,
        timeout_s: float | None = None,
        input_text: str | None = None,
    ) -> SandboxV2Result:
        if not argv:
            raise ValueError("argv must be non-empty")
        timeout = (
            self.config.docker_timeout_s
            if timeout_s is None
            else float(timeout_s)
        )
        container_cwd = self._container_cwd(cwd)
        command = build_docker_command(
            self.workdir,
            [str(part) for part in argv],
            self.config,
            docker_path=self.detection.docker_path or "docker",
            container_cwd=container_cwd,
            interactive=input_text is not None,
        )
        if not self.available:
            return self._blocked_result(command, timeout)
        start = time.perf_counter()
        try:
            completed = subprocess.run(
                command,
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
            return SandboxV2Result(
                ok=False,
                returncode=-1,
                stdout=_truncate_output(
                    stdout, self.config.max_output_chars
                ),
                stderr=_truncate_output(
                    stderr + f"\n[timeout after {timeout}s]",
                    self.config.max_output_chars,
                ),
                timed_out=True,
                duration_s=time.perf_counter() - start,
                backend=self.name,
                command=command,
                isolation={
                    "backend": self.name,
                    "docker_available": True,
                    "network_blocked": bool(self.config.block_network),
                    "read_only": True,
                    "cap_drop_all": True,
                    "timeout_s": float(timeout),
                },
            )
        except OSError as exc:
            return SandboxV2Result(
                ok=False,
                returncode=-1,
                stdout="",
                stderr=str(exc),
                timed_out=False,
                duration_s=time.perf_counter() - start,
                backend=self.name,
                command=command,
                isolation={
                    "backend": self.name,
                    "docker_available": True,
                    "network_blocked": bool(self.config.block_network),
                    "timeout_s": float(timeout),
                },
            )
        return SandboxV2Result(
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
            backend=self.name,
            command=command,
            isolation={
                "backend": self.name,
                "docker_available": True,
                "network_blocked": bool(self.config.block_network),
                "read_only": True,
                "cap_drop_all": True,
                "timeout_s": float(timeout),
            },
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
    ) -> SandboxV2Result:
        script = self._write_script(code)
        try:
            return self.run_command(
                ["python", "-B", script.name],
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
    ) -> SandboxV2Result:
        command = [
            "python",
            "-B",
            "-m",
            "pytest",
            *(args if args is not None else ["-q"]),
        ]
        return self.run_command(command, cwd=cwd, timeout_s=timeout_s)


class SandboxV2:
    """Facade that selects Docker or the hardened subprocess fallback."""

    def __init__(
        self,
        workdir: str | Path | None = None,
        config: SandboxV2Config | None = None,
        docker_detection: DockerDetection | None = None,
    ) -> None:
        self.config = config or SandboxV2Config()
        self.docker_detection = docker_detection
        if self.config.backend in {"auto", "docker"} and docker_detection is None:
            self.docker_detection = detect_docker(self.config)
        if self.config.backend == "docker":
            self._backend: SubprocessBackend | DockerBackend = DockerBackend(
                workdir, self.config, self.docker_detection
            )
        elif self.config.backend == "auto" and (
            self.docker_detection is not None
            and self.docker_detection.available
        ):
            self._backend = DockerBackend(
                workdir, self.config, self.docker_detection
            )
        else:
            self._backend = SubprocessBackend(workdir, self.config)
        self.workdir = self._backend.workdir

    @property
    def backend_name(self) -> str:
        return self._backend.name

    @property
    def backend(self) -> SubprocessBackend | DockerBackend:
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
    ) -> SandboxV2Result:
        return self._backend.run_command(
            argv, cwd=cwd, timeout_s=timeout_s, input_text=input_text
        )

    def run_python(
        self,
        code: str,
        cwd: str | Path | None = None,
        timeout_s: float | None = None,
    ) -> SandboxV2Result:
        return self._backend.run_python(code, cwd=cwd, timeout_s=timeout_s)

    def run_pytest(
        self,
        args: list[str] | None = None,
        cwd: str | Path | None = None,
        timeout_s: float | None = None,
    ) -> SandboxV2Result:
        return self._backend.run_pytest(
            args, cwd=cwd, timeout_s=timeout_s
        )

    def cleanup(self) -> None:
        self._backend.cleanup()

    def __enter__(self) -> "SandboxV2":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.cleanup()


def _network_probe_script() -> str:
    return (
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


def _env_probe_script() -> str:
    return (
        "import os\n"
        "print('SENTINEL', os.environ.get('TINY_LLM_SANDBOX_SENTINEL'))\n"
        "print('SECRET', os.environ.get('ANTHROPIC_API_KEY'))\n"
        "print('SANDBOX', os.environ.get('TINY_LLM_SANDBOX_V2'))\n"
        "print('HOME', os.environ.get('HOME'))\n"
        "print('TMP', os.environ.get('TMP') or os.environ.get('TMPDIR'))\n"
        "print('CWD', os.getcwd())\n"
    )


def _parse_probe_lines(stdout: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line in str(stdout or "").splitlines():
        if " " in line:
            key, value = line.split(" ", 1)
            parsed[key.strip()] = value.strip()
        elif line.strip():
            parsed[line.strip()] = ""
    return parsed


def run_isolation_checks(sandbox: SandboxV2) -> dict:
    """Run network, env, cwd, traversal, timeout, and limit checks."""
    checks: dict = {}

    network = sandbox.run_python(_network_probe_script())
    network_stdout = network.stdout.strip()
    checks["network_blocked"] = bool(
        network.ok
        and "CONNECT_BLOCKED" in network_stdout
        and "DNS_BLOCKED" in network_stdout
        and "CONNECT_ALLOWED" not in network_stdout
        and "DNS_ALLOWED" not in network_stdout
    )
    checks["network_stdout"] = network_stdout
    checks["network_blocked_result"] = network.blocked

    previous_sentinel = os.environ.get("TINY_LLM_SANDBOX_SENTINEL")
    os.environ["TINY_LLM_SANDBOX_SENTINEL"] = "parent-secret-value"
    original_output_limit = sandbox.config.max_output_chars
    sandbox.config.max_output_chars = max(4000, int(original_output_limit))
    try:
        env_result = sandbox.run_python(_env_probe_script())
    finally:
        sandbox.config.max_output_chars = original_output_limit
        if previous_sentinel is None:
            os.environ.pop("TINY_LLM_SANDBOX_SENTINEL", None)
        else:
            os.environ["TINY_LLM_SANDBOX_SENTINEL"] = previous_sentinel
    env_lines = _parse_probe_lines(env_result.stdout)
    cwd_value = env_lines.get("CWD", "")

    def _inside_workdir(value: str) -> bool:
        if not value:
            return False
        try:
            Path(value).resolve().relative_to(sandbox.workdir.resolve())
            return True
        except (ValueError, OSError):
            return False

    cwd_jailed = _inside_workdir(cwd_value)
    home_value = env_lines.get("HOME", "")
    tmp_value = env_lines.get("TMP", "")
    env_scrubbed = bool(
        env_result.ok
        and env_lines.get("SENTINEL") == "None"
        and env_lines.get("SECRET") == "None"
        and env_lines.get("SANDBOX") == "1"
        and _inside_workdir(home_value)
        and _inside_workdir(tmp_value)
    )
    checks["env_scrubbed"] = env_scrubbed
    checks["env_stdout"] = env_result.stdout.strip()
    checks["cwd_jailed"] = bool(env_result.ok and cwd_jailed)
    checks["cwd"] = cwd_value

    traversal_blocked = True
    traversal_details: list[str] = []
    for label, action in (
        ("write_parent", lambda: sandbox.write_file("../escape.txt", "nope")),
        ("read_parent", lambda: sandbox.read_file("../outside.txt")),
        (
            "cwd_parent",
            lambda: sandbox.run_command(
                [sandbox.config.python_executable, "-c", "print(1)"], cwd=".."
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
    with tempfile.TemporaryDirectory(prefix="tiny_llm_sandbox_outside_") as outside:
        outside_path = Path(outside).resolve()
        link_path = sandbox.workdir / "escape_link"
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
    checks["path_traversal_blocked"] = bool(traversal_blocked)
    checks["path_traversal_details"] = traversal_details
    checks["symlink_escape_blocked"] = symlink_blocked

    timeout_result = sandbox.run_python(
        "import time\ntime.sleep(30)\n", timeout_s=0.5
    )
    checks["timeout_enforced"] = bool(
        timeout_result.timed_out and timeout_result.duration_s < 15.0
    )
    checks["timeout_duration_s"] = float(timeout_result.duration_s)

    truncation_result = sandbox.run_python("print('x' * 10000)\n")
    limit = sandbox.config.max_output_chars
    checks["output_truncated"] = bool(
        truncation_result.ok
        and len(truncation_result.stdout) <= limit + 64
        and "truncated" in truncation_result.stdout
    )
    checks["output_length"] = len(truncation_result.stdout)

    if os.name == "posix":
        resource_result = sandbox.run_python(
            "import resource\n"
            "print('AS', resource.getrlimit(resource.RLIMIT_AS)[0])\n"
            "print('CPU', resource.getrlimit(resource.RLIMIT_CPU)[0])\n"
        )
        resource_lines = _parse_probe_lines(resource_result.stdout)
        expected_as = int(sandbox.config.memory_limit_mb) * 1024 * 1024
        expected_cpu = int(sandbox.config.cpu_limit_s)
        checks["resource_limits_supported"] = True
        checks["resource_limits_ok"] = bool(
            resource_result.ok
            and resource_lines.get("AS") == str(expected_as)
            and resource_lines.get("CPU") == str(expected_cpu)
        )
        checks["resource_stdout"] = resource_result.stdout.strip()
        allocation = sandbox.run_python(
            "data = bytearray("
            f"{int(sandbox.config.memory_limit_mb) * 1024 * 1024 * 2}"
            ")\nprint('ALLOCATED', len(data))\n"
        )
        checks["memory_limit_enforced"] = bool(
            not allocation.ok
            or "ALLOCATED" not in allocation.stdout
        )
        checks["memory_limit_stdout"] = (
            allocation.stdout.strip() or allocation.stderr.strip()
        )[:200]
    else:
        checks["resource_limits_supported"] = False
        checks["resource_limits_ok"] = None
        checks["memory_limit_enforced"] = None
        checks["resource_limits_note"] = (
            "POSIX resource limits are unavailable on this platform; "
            "wall-clock timeout and output limits still apply."
        )

    if sandbox.docker_detection is not None:
        detection = sandbox.docker_detection
        checks["docker_available"] = bool(detection.available)
        checks["docker_blocked"] = not bool(detection.available)
        checks["docker_blocker"] = detection.blocker
    else:
        checks["docker_available"] = None
        checks["docker_blocked"] = None
        checks["docker_blocker"] = None
    return checks


def run_task_suite(sandbox: SandboxV2) -> list[dict]:
    """Run a small suite of sandboxed tasks and record pass/fail details."""
    tasks: list[dict] = []

    def _record(
        name: str,
        description: str,
        passed: bool | None,
        detail: str,
        result: SandboxV2Result | None = None,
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
            entry["returncode"] = int(result.returncode)
            entry["timed_out"] = bool(result.timed_out)
            entry["duration_s"] = float(result.duration_s)
            entry["backend"] = result.backend
            entry["blocked"] = bool(result.blocked)
            entry["blocker"] = result.blocker
            entry["stdout_preview"] = result.stdout[:300]
            entry["stderr_preview"] = result.stderr[:300]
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
    output_text = ""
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
    pytest_result = sandbox.run_pytest(["-q"])
    _record(
        "pytest_pass",
        "Write a passing pytest file and run pytest.",
        bool(pytest_result.ok and "1 passed" in pytest_result.stdout),
        f"stdout={pytest_result.stdout.strip()[-120:]!r}",
        pytest_result,
    )

    network_result = sandbox.run_python(_network_probe_script())
    _record(
        "network_blocked",
        "Attempt a TCP connection and DNS lookup from inside the sandbox.",
        bool(
            network_result.ok
            and "CONNECT_BLOCKED" in network_result.stdout
            and "DNS_BLOCKED" in network_result.stdout
            and "CONNECT_ALLOWED" not in network_result.stdout
            and "DNS_ALLOWED" not in network_result.stdout
        ),
        f"stdout={network_result.stdout.strip()!r}",
        network_result,
    )

    timeout_result = sandbox.run_python(
        "import time\ntime.sleep(30)\n", timeout_s=0.5
    )
    _record(
        "timeout_enforced",
        "Run a 5-second sleep with a 0.5-second timeout.",
        bool(timeout_result.timed_out and timeout_result.duration_s < 15.0),
        f"timed_out={timeout_result.timed_out} duration={timeout_result.duration_s:.3f}s",
        timeout_result,
    )

    previous_sentinel = os.environ.get("TINY_LLM_SANDBOX_SENTINEL")
    os.environ["TINY_LLM_SANDBOX_SENTINEL"] = "parent-secret-value"
    try:
        env_result = sandbox.run_python(_env_probe_script())
    finally:
        if previous_sentinel is None:
            os.environ.pop("TINY_LLM_SANDBOX_SENTINEL", None)
        else:
            os.environ["TINY_LLM_SANDBOX_SENTINEL"] = previous_sentinel
    env_lines = _parse_probe_lines(env_result.stdout)
    _record(
        "env_scrubbed",
        "Verify parent secrets are absent and sandbox markers are present.",
        bool(
            env_result.ok
            and env_lines.get("SENTINEL") == "None"
            and env_lines.get("SECRET") == "None"
            and env_lines.get("SANDBOX") == "1"
        ),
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

    if os.name == "posix":
        allocation = sandbox.run_python(
            "data = bytearray("
            f"{int(sandbox.config.memory_limit_mb) * 1024 * 1024 * 2}"
            ")\nprint('ALLOCATED', len(data))\n"
        )
        _record(
            "memory_limit",
            "Allocate twice the configured memory limit.",
            bool(not allocation.ok or "ALLOCATED" not in allocation.stdout),
            f"stdout={allocation.stdout.strip()[:120]!r} stderr={allocation.stderr.strip()[:120]!r}",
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


def _docker_section(
    config: SandboxV2Config, detection: DockerDetection | None
) -> dict:
    if detection is None:
        detection = detect_docker(config)
    sample_argv = ["python", "-c", "print('hello')"]
    preview = build_docker_command(
        Path.cwd(),
        sample_argv,
        config,
        docker_path=detection.docker_path or "docker",
    )
    return {
        "available": bool(detection.available),
        "blocked": not bool(detection.available),
        "blocker": detection.blocker,
        "docker_path": detection.docker_path,
        "server_version": detection.server_version,
        "detection_command": list(detection.command),
        "image": config.docker_image,
        "network": "none" if config.block_network else "bridge",
        "memory_mb": int(config.docker_memory_mb),
        "cpus": float(config.docker_cpus),
        "pids_limit": int(config.docker_pids_limit),
        "read_only": True,
        "cap_drop": "ALL",
        "no_new_privileges": True,
        "tmpfs": f"/tmp:rw,noexec,nosuid,size={int(config.docker_tmpfs_mb)}m",
        "command_preview": preview,
    }


def run_sandbox_v2_evaluation(
    results_path: str | Path = DEFAULT_RESULTS,
    config: SandboxV2Config | None = None,
    workdir: str | Path | None = None,
) -> dict:
    """Run isolation checks and the task suite, then write the results JSON."""
    cfg = config or SandboxV2Config()
    results_file = Path(results_path)
    detection = detect_docker(cfg)
    with tempfile.TemporaryDirectory(prefix="tiny_llm_sandbox_v2_eval_") as tmp:
        sandbox_dir = Path(workdir) if workdir is not None else Path(tmp) / "work"
        sandbox = SandboxV2(
            workdir=sandbox_dir, config=cfg, docker_detection=detection
        )
        try:
            isolation = run_isolation_checks(sandbox)
            tasks = run_task_suite(sandbox)
            backend_used = sandbox.backend_name
            workdir_path = str(sandbox.workdir)
        finally:
            sandbox.cleanup()

    check_keys = (
        "network_blocked",
        "env_scrubbed",
        "cwd_jailed",
        "path_traversal_blocked",
        "symlink_escape_blocked",
        "timeout_enforced",
        "output_truncated",
        "resource_limits_ok",
        "memory_limit_enforced",
    )
    boolean_checks = {
        key: isolation[key]
        for key in check_keys
        if isinstance(isolation.get(key), bool)
    }
    checks_passed = sum(1 for value in boolean_checks.values() if value)
    checks_total = len(boolean_checks)
    failed_checks = sorted(
        key for key, value in boolean_checks.items() if not value
    )
    executed_tasks = [task for task in tasks if task["passed"] is not None]
    passed_tasks = [task for task in executed_tasks if task["passed"]]
    skipped_tasks = [task for task in tasks if task["passed"] is None]
    task_success_rate = (
        len(passed_tasks) / len(executed_tasks) if executed_tasks else 0.0
    )
    docker = _docker_section(cfg, detection)
    top_blocked = bool(
        cfg.backend == "docker" and not detection.available
    )
    summary = {
        "backend_requested": cfg.backend,
        "backend_used": backend_used,
        "docker_available": bool(detection.available),
        "docker_blocked": not bool(detection.available),
        "docker_blocker": detection.blocker,
        "isolation_checks_passed": checks_passed,
        "isolation_checks_total": checks_total,
        "isolation_checks_failed": failed_checks,
        "tasks_total": len(tasks),
        "tasks_executed": len(executed_tasks),
        "tasks_passed": len(passed_tasks),
        "tasks_skipped": len(skipped_tasks),
        "task_success_rate": float(task_success_rate),
        "network_blocked": isolation.get("network_blocked"),
        "env_scrubbed": isolation.get("env_scrubbed"),
        "cwd_jailed": isolation.get("cwd_jailed"),
        "path_traversal_blocked": isolation.get("path_traversal_blocked"),
        "symlink_escape_blocked": isolation.get("symlink_escape_blocked"),
        "timeout_enforced": isolation.get("timeout_enforced"),
        "output_truncated": isolation.get("output_truncated"),
        "resource_limits_supported": isolation.get(
            "resource_limits_supported"
        ),
        "resource_limits_ok": isolation.get("resource_limits_ok"),
        "memory_limit_enforced": isolation.get("memory_limit_enforced"),
    }
    if top_blocked:
        verdict = (
            f"blocked: Docker backend unavailable ({detection.blocker})"
        )
    else:
        docker_note = (
            "Docker backend available"
            if detection.available
            else f"Docker backend blocked ({detection.blocker})"
        )
        verdict = (
            f"{backend_used} sandbox passed {checks_passed}/{checks_total} "
            f"isolation checks and {len(passed_tasks)}/{len(executed_tasks)} "
            f"tasks; {docker_note}."
        )
    results = {
        "verdict": verdict,
        "summary": summary,
        "config": {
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
            "platform": os.name,
            "workdir": workdir_path,
        },
        "docker": docker,
        "isolation_checks": isolation,
        "tasks": tasks,
        "caveats": [
            "The subprocess fallback isolates the working directory through the sandbox API and cwd, but without OS-level namespaces a child process can still attempt relative-path writes outside the jail; Docker provides the stronger filesystem boundary when the daemon is available.",
            "Network blocking in the subprocess fallback uses a sitecustomize socket shim plus dead proxy variables; it is a Python-level guard, not a kernel firewall.",
            "POSIX resource limits (RLIMIT_AS/RLIMIT_CPU/RLIMIT_FSIZE) are applied via preexec_fn; Windows relies on wall-clock timeout and output limits.",
            "Docker backend availability is probed at runtime; when the daemon is unavailable the report records blocked=true with the exact docker info error.",
        ],
    }
    if top_blocked:
        results["blocked"] = True
        results["blocker"] = detection.blocker or "docker daemon unavailable"
    results_file.parent.mkdir(parents=True, exist_ok=True)
    results_file.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Phase 10 sandbox v2 isolation checks and task suite."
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
    parser.add_argument("--docker-memory-mb", type=int, default=512)
    parser.add_argument("--docker-cpus", type=float, default=1.0)
    parser.add_argument("--docker-pids-limit", type=int, default=64)
    parser.add_argument("--docker-timeout", type=float, default=30.0)
    parser.add_argument("--docker-check-timeout", type=float, default=5.0)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    config = SandboxV2Config(
        backend=args.backend,
        timeout_s=args.timeout,
        max_output_chars=args.max_output_chars,
        memory_limit_mb=args.memory_mb,
        cpu_limit_s=args.cpu_limit,
        docker_image=args.docker_image,
        docker_memory_mb=args.docker_memory_mb,
        docker_cpus=args.docker_cpus,
        docker_pids_limit=args.docker_pids_limit,
        docker_timeout_s=args.docker_timeout,
        docker_check_timeout_s=args.docker_check_timeout,
    )
    try:
        results = run_sandbox_v2_evaluation(
            results_path=args.results, config=config
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    summary = results["summary"]
    print(results["verdict"])
    print(
        f"Backend: requested={summary['backend_requested']} "
        f"used={summary['backend_used']} "
        f"docker_available={summary['docker_available']}"
    )
    print(
        f"Isolation checks: {summary['isolation_checks_passed']}/"
        f"{summary['isolation_checks_total']} passed"
    )
    print(
        f"Tasks: {summary['tasks_passed']}/{summary['tasks_executed']} passed "
        f"({summary['tasks_skipped']} skipped)"
    )
    print(f"Wrote {args.results}")
    return 0 if not results.get("blocked", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
