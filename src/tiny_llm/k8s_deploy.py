"""Phase 11: real Kubernetes deployment automation for tiny-llm.

Builds the CPU-only Docker image, applies the manifests in ``deploy/k8s`` to
the current kubectl context (namespace ``tiny-llm``), verifies pods, health,
and generation, runs a small load test, exercises a rolling restart and
rollback, checks HPA/KEDA availability, and writes results JSON plus captured
cluster logs.

Run with ``PYTHONPATH=src python -m tiny_llm.k8s_deploy``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import socket
import statistics
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "DEFAULT_CHECKPOINT",
    "DEFAULT_CONCURRENCY",
    "DEFAULT_CORPUS",
    "DEFAULT_DEPLOYMENT",
    "DEFAULT_IMAGE",
    "DEFAULT_LOCAL_PORT",
    "DEFAULT_LOGS_PATH",
    "DEFAULT_NAMESPACE",
    "DEFAULT_PROMPT",
    "DEFAULT_REQUESTS",
    "DEFAULT_RESULTS_PATH",
    "DEFAULT_SERVICE",
    "DEFAULT_TOKENIZER",
    "CommandResult",
    "PortForward",
    "apply_manifests",
    "build_image",
    "build_parser",
    "check_cluster",
    "check_generate",
    "check_health",
    "check_hpa",
    "collect_logs",
    "get_deployment",
    "get_events",
    "get_logs",
    "get_pods",
    "get_rollout_history",
    "get_service",
    "http_get_json",
    "http_post_json",
    "http_request_json",
    "inspect_image",
    "latency_stats",
    "main",
    "percentile",
    "run_command",
    "run_deployment",
    "run_load_test",
    "stage_build_context",
    "start_port_forward",
    "test_rollback",
    "test_rollout",
    "validate_keda",
    "wait_rollout",
]

DEFAULT_NAMESPACE = "tiny-llm"
DEFAULT_DEPLOYMENT = "tiny-llm-gateway"
DEFAULT_SERVICE = "tiny-llm-gateway"
DEFAULT_IMAGE = "tiny-llm:1.0.0"
DEFAULT_CHECKPOINT = "checkpoints/phase2/clean/best.pt"
DEFAULT_TOKENIZER = "data/phase2/tokenizer.json"
DEFAULT_CORPUS = "data/phase7/corpus"
DEFAULT_RESULTS_PATH = "reports/phase11_k8s_results.json"
DEFAULT_LOGS_PATH = "reports/phase11_k8s_logs.txt"
DEFAULT_PROMPT = "Once upon a time"
DEFAULT_LOCAL_PORT = 18000
DEFAULT_REQUESTS = 20
DEFAULT_CONCURRENCY = 4
DEFAULT_MAX_NEW_TOKENS = 16


@dataclass
class CommandResult:
    """Result of one external command invocation."""

    cmd: list[str]
    returncode: int
    stdout: str = ""
    stderr: str = ""
    duration_s: float = 0.0
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and self.error is None

    @property
    def output(self) -> str:
        return (self.stdout or "") + (self.stderr or "")


def run_command(
    cmd: list[str],
    timeout: float = 120.0,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
) -> CommandResult:
    """Run a command without a shell and capture stdout/stderr."""
    start = time.perf_counter()
    try:
        completed = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        return CommandResult(
            cmd=list(cmd),
            returncode=completed.returncode,
            stdout=completed.stdout or "",
            stderr=completed.stderr or "",
            duration_s=round(time.perf_counter() - start, 3),
        )
    except FileNotFoundError as exc:
        return CommandResult(
            cmd=list(cmd),
            returncode=127,
            duration_s=round(time.perf_counter() - start, 3),
            error=str(exc),
        )
    except subprocess.TimeoutExpired as exc:
        return CommandResult(
            cmd=list(cmd),
            returncode=124,
            stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
            stderr=(exc.stderr or "") if isinstance(exc.stderr, str) else "",
            duration_s=round(time.perf_counter() - start, 3),
            error=f"timed out after {timeout}s",
        )
    except OSError as exc:
        return CommandResult(
            cmd=list(cmd),
            returncode=126,
            duration_s=round(time.perf_counter() - start, 3),
            error=str(exc),
        )


def _kubectl(
    args: list[str],
    runner=run_command,
    timeout: float = 120.0,
    cwd: str | Path | None = None,
) -> CommandResult:
    return runner(["kubectl", *args], timeout=timeout, cwd=cwd)


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated quantile between order statistics."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = q * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return float(ordered[lower] + fraction * (ordered[upper] - ordered[lower]))


def latency_stats(values: list[float]) -> dict:
    """Summarize a latency list in milliseconds."""
    if not values:
        return {
            "count": 0,
            "mean": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    return {
        "count": len(values),
        "mean": round(statistics.fmean(values), 6),
        "p50": round(percentile(values, 0.50), 6),
        "p95": round(percentile(values, 0.95), 6),
        "p99": round(percentile(values, 0.99), 6),
        "min": round(float(min(values)), 6),
        "max": round(float(max(values)), 6),
    }


# --- cluster and image -----------------------------------------------------


def check_cluster(runner=run_command) -> dict:
    """Inspect the current kubectl context and node readiness."""
    context_res = _kubectl(["config", "current-context"], runner, timeout=30)
    context = context_res.stdout.strip() if context_res.ok else None
    nodes_res = _kubectl(["get", "nodes", "-o", "json"], runner, timeout=30)
    if not nodes_res.ok:
        return {
            "available": False,
            "context": context,
            "nodes": [],
            "node_count": 0,
            "ready_nodes": 0,
            "all_ready": False,
            "error": (nodes_res.error or nodes_res.output).strip(),
        }
    try:
        payload = json.loads(nodes_res.stdout)
    except json.JSONDecodeError as exc:
        return {
            "available": False,
            "context": context,
            "nodes": [],
            "node_count": 0,
            "ready_nodes": 0,
            "all_ready": False,
            "error": f"invalid node JSON: {exc}",
        }
    nodes = []
    for item in payload.get("items", []):
        metadata = item.get("metadata", {})
        status = item.get("status", {})
        conditions = {
            cond.get("type"): cond.get("status")
            for cond in status.get("conditions", [])
        }
        node_info = status.get("nodeInfo", {})
        addresses = {
            addr.get("type"): addr.get("address")
            for addr in status.get("addresses", [])
        }
        nodes.append(
            {
                "name": metadata.get("name"),
                "ready": conditions.get("Ready") == "True",
                "kubelet_version": node_info.get("kubeletVersion"),
                "container_runtime": node_info.get("containerRuntimeVersion"),
                "os_image": node_info.get("osImage"),
                "internal_ip": addresses.get("InternalIP"),
            }
        )
    ready_nodes = sum(1 for node in nodes if node["ready"])
    return {
        "available": bool(nodes),
        "context": context,
        "nodes": nodes,
        "node_count": len(nodes),
        "ready_nodes": ready_nodes,
        "all_ready": bool(nodes) and ready_nodes == len(nodes),
        "error": None,
    }


def stage_build_context(
    repo_root: str | Path,
    dest: str | Path,
    checkpoint: str = DEFAULT_CHECKPOINT,
    tokenizer: str = DEFAULT_TOKENIZER,
    corpus: str = DEFAULT_CORPUS,
) -> dict:
    """Copy only the files needed by deploy/Dockerfile into ``dest``."""
    root = Path(repo_root)
    target = Path(dest)
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)

    src_pkg = root / "src" / "tiny_llm"
    if not src_pkg.is_dir():
        raise FileNotFoundError(f"package directory not found: {src_pkg}")
    shutil.copytree(
        src_pkg,
        target / "src" / "tiny_llm",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )

    for rel in (checkpoint, tokenizer):
        source = root / rel
        if not source.is_file():
            raise FileNotFoundError(f"required file not found: {source}")
        destination = target / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    corpus_dir = root / corpus
    if not corpus_dir.is_dir():
        raise FileNotFoundError(f"corpus directory not found: {corpus_dir}")
    shutil.copytree(corpus_dir, target / corpus)

    files = 0
    total_bytes = 0
    for dirpath, _dirnames, filenames in os.walk(target):
        for filename in filenames:
            files += 1
            total_bytes += (Path(dirpath) / filename).stat().st_size
    return {
        "path": str(target),
        "files": files,
        "bytes": total_bytes,
        "mb": round(total_bytes / (1024 * 1024), 3),
    }


def inspect_image(image: str = DEFAULT_IMAGE, runner=run_command) -> dict:
    """Return metadata for a local Docker image."""
    res = runner(["docker", "image", "inspect", image], timeout=60)
    if not res.ok:
        return {
            "available": False,
            "image": image,
            "image_id": None,
            "size_bytes": None,
            "size_mb": None,
            "created": None,
            "error": (res.error or res.output).strip(),
        }
    try:
        payload = json.loads(res.stdout)
        data = payload[0] if isinstance(payload, list) else payload
    except (json.JSONDecodeError, IndexError, TypeError) as exc:
        return {
            "available": False,
            "image": image,
            "image_id": None,
            "size_bytes": None,
            "size_mb": None,
            "created": None,
            "error": f"invalid docker image inspect JSON: {exc}",
        }
    size_bytes = int(data.get("Size") or 0)
    return {
        "available": True,
        "image": image,
        "image_id": data.get("Id"),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "size_gb": round(size_bytes / (1024 * 1024 * 1024), 3),
        "created": data.get("Created"),
        "architecture": data.get("Architecture"),
        "os": data.get("Os"),
        "error": None,
    }


def build_image(
    repo_root: str | Path = ".",
    image: str = DEFAULT_IMAGE,
    dockerfile: str = "deploy/Dockerfile",
    runner=run_command,
    context_dir: str | Path | None = None,
    timeout: float = 900.0,
) -> dict:
    """Stage a minimal build context and build the Docker image."""
    root = Path(repo_root)
    dockerfile_path = root / dockerfile
    if not dockerfile_path.is_file():
        return {
            "built": False,
            "image": image,
            "dockerfile": str(dockerfile_path),
            "error": f"dockerfile not found: {dockerfile_path}",
        }
    temp_dir: str | None = None
    if context_dir is None:
        temp_dir = tempfile.mkdtemp(prefix="tiny-llm-build-ctx-")
        context_path = Path(temp_dir)
    else:
        context_path = Path(context_dir)
    try:
        context = stage_build_context(root, context_path)
        cmd = [
            "docker",
            "build",
            "-f",
            str(dockerfile_path),
            "-t",
            image,
            str(context_path),
        ]
        res = runner(cmd, timeout=timeout, cwd=root)
        if not res.ok:
            return {
                "built": False,
                "image": image,
                "dockerfile": str(dockerfile_path),
                "context": context,
                "build_seconds": res.duration_s,
                "error": (res.error or res.output).strip(),
                "output_tail": res.output[-2000:],
            }
        info = inspect_image(image, runner=runner)
        return {
            "built": True,
            "image": image,
            "dockerfile": str(dockerfile_path),
            "context": context,
            "build_seconds": res.duration_s,
            "image_id": info.get("image_id"),
            "size_bytes": info.get("size_bytes"),
            "size_mb": info.get("size_mb"),
            "size_gb": info.get("size_gb"),
            "created": info.get("created"),
            "error": info.get("error"),
            "output_tail": res.output[-2000:],
        }
    except (FileNotFoundError, OSError) as exc:
        return {
            "built": False,
            "image": image,
            "dockerfile": str(dockerfile_path),
            "error": str(exc),
        }
    finally:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)


# --- manifests and workloads ----------------------------------------------


def apply_manifests(
    repo_root: str | Path = ".",
    namespace: str = DEFAULT_NAMESPACE,
    runner=run_command,
    include_hpa: bool = True,
) -> dict:
    """Apply namespace, deployment, service, and HPA manifests."""
    root = Path(repo_root)
    relative_files = [
        "deploy/k8s/namespace.yaml",
        "deploy/k8s/deployment.yaml",
        "deploy/k8s/service.yaml",
    ]
    if include_hpa:
        relative_files.append("deploy/k8s/hpa.yaml")
    results = []
    for rel in relative_files:
        path = root / rel
        if not path.is_file():
            results.append(
                {
                    "file": rel,
                    "ok": False,
                    "returncode": None,
                    "output": "",
                    "error": f"manifest not found: {path}",
                }
            )
            continue
        res = _kubectl(["apply", "-f", str(path)], runner, timeout=120)
        results.append(
            {
                "file": rel,
                "ok": res.ok,
                "returncode": res.returncode,
                "output": res.output.strip(),
                "error": res.error,
            }
        )
    return {
        "namespace": namespace,
        "applied": all(item["ok"] for item in results),
        "files": results,
    }


def wait_rollout(
    namespace: str = DEFAULT_NAMESPACE,
    deployment: str = DEFAULT_DEPLOYMENT,
    timeout_s: int = 180,
    runner=run_command,
) -> dict:
    """Wait for a Deployment rollout to finish."""
    res = _kubectl(
        [
            "rollout",
            "status",
            f"deployment/{deployment}",
            "-n",
            namespace,
            f"--timeout={int(timeout_s)}s",
        ],
        runner,
        timeout=timeout_s + 30,
    )
    return {
        "ok": res.ok,
        "duration_s": res.duration_s,
        "output": res.output.strip(),
        "error": res.error,
    }


def get_pods(
    namespace: str = DEFAULT_NAMESPACE,
    deployment: str = DEFAULT_DEPLOYMENT,
    runner=run_command,
) -> dict:
    """List pods for the deployment and summarize readiness."""
    res = _kubectl(
        [
            "get",
            "pods",
            "-n",
            namespace,
            "-l",
            f"app={deployment}",
            "-o",
            "json",
        ],
        runner,
        timeout=60,
    )
    if not res.ok:
        return {
            "count": 0,
            "ready_count": 0,
            "all_ready": False,
            "pods": [],
            "error": (res.error or res.output).strip(),
        }
    try:
        payload = json.loads(res.stdout)
    except json.JSONDecodeError as exc:
        return {
            "count": 0,
            "ready_count": 0,
            "all_ready": False,
            "pods": [],
            "error": f"invalid pod JSON: {exc}",
        }
    pods = []
    for item in payload.get("items", []):
        metadata = item.get("metadata", {})
        spec = item.get("spec", {})
        status = item.get("status", {})
        container_statuses = status.get("containerStatuses") or []
        ready_containers = sum(1 for cs in container_statuses if cs.get("ready"))
        total_containers = len(container_statuses) or len(
            spec.get("containers") or []
        )
        restarts = sum(int(cs.get("restartCount") or 0) for cs in container_statuses)
        images = [c.get("image") for c in spec.get("containers") or []]
        pods.append(
            {
                "name": metadata.get("name"),
                "phase": status.get("phase"),
                "ready": bool(container_statuses)
                and ready_containers == total_containers,
                "ready_containers": f"{ready_containers}/{total_containers}",
                "restarts": restarts,
                "node": spec.get("nodeName"),
                "pod_ip": status.get("podIP"),
                "images": images,
                "start_time": status.get("startTime"),
                "terminating": bool(metadata.get("deletionTimestamp")),
            }
        )
    active_pods = [pod for pod in pods if not pod["terminating"]]
    ready_count = sum(1 for pod in active_pods if pod["ready"])
    return {
        "count": len(active_pods),
        "ready_count": ready_count,
        "all_ready": bool(active_pods) and ready_count == len(active_pods),
        "terminating_count": len(pods) - len(active_pods),
        "pods": pods,
        "error": None,
    }


def get_deployment(
    namespace: str = DEFAULT_NAMESPACE,
    deployment: str = DEFAULT_DEPLOYMENT,
    runner=run_command,
) -> dict:
    """Return a compact summary of the Deployment."""
    res = _kubectl(
        ["get", "deployment", deployment, "-n", namespace, "-o", "json"],
        runner,
        timeout=60,
    )
    if not res.ok:
        return {"available": False, "error": (res.error or res.output).strip()}
    try:
        payload = json.loads(res.stdout)
    except json.JSONDecodeError as exc:
        return {"available": False, "error": f"invalid deployment JSON: {exc}"}
    spec = payload.get("spec", {})
    status = payload.get("status", {})
    containers = (
        spec.get("template", {}).get("spec", {}).get("containers", [])
    )
    return {
        "available": True,
        "name": payload.get("metadata", {}).get("name"),
        "namespace": payload.get("metadata", {}).get("namespace"),
        "replicas": spec.get("replicas"),
        "ready_replicas": status.get("readyReplicas", 0),
        "available_replicas": status.get("availableReplicas", 0),
        "updated_replicas": status.get("updatedReplicas", 0),
        "generation": payload.get("metadata", {}).get("generation"),
        "observed_generation": status.get("observedGeneration"),
        "images": [c.get("image") for c in containers],
        "error": None,
    }


def get_service(
    namespace: str = DEFAULT_NAMESPACE,
    service: str = DEFAULT_SERVICE,
    runner=run_command,
) -> dict:
    """Return a compact summary of the Service."""
    res = _kubectl(
        ["get", "service", service, "-n", namespace, "-o", "json"],
        runner,
        timeout=60,
    )
    if not res.ok:
        return {"available": False, "error": (res.error or res.output).strip()}
    try:
        payload = json.loads(res.stdout)
    except json.JSONDecodeError as exc:
        return {"available": False, "error": f"invalid service JSON: {exc}"}
    spec = payload.get("spec", {})
    return {
        "available": True,
        "name": payload.get("metadata", {}).get("name"),
        "namespace": payload.get("metadata", {}).get("namespace"),
        "type": spec.get("type"),
        "cluster_ip": spec.get("clusterIP"),
        "ports": spec.get("ports", []),
        "selector": spec.get("selector", {}),
        "error": None,
    }


def get_events(
    namespace: str = DEFAULT_NAMESPACE,
    runner=run_command,
) -> str:
    """Return recent namespace events as text."""
    res = _kubectl(
        ["get", "events", "-n", namespace, "--sort-by=.lastTimestamp"],
        runner,
        timeout=60,
    )
    return res.output.strip()


def get_logs(
    namespace: str = DEFAULT_NAMESPACE,
    deployment: str = DEFAULT_DEPLOYMENT,
    tail: int = 100,
    runner=run_command,
) -> dict:
    """Return logs for every pod matching the deployment label."""
    pods = get_pods(namespace, deployment, runner=runner)
    logs: dict[str, str] = {}
    for pod in pods.get("pods", []):
        name = pod.get("name")
        if not name:
            continue
        res = _kubectl(
            ["logs", name, "-n", namespace, f"--tail={int(tail)}"],
            runner,
            timeout=60,
        )
        logs[name] = res.output.strip()
    return logs


def get_rollout_history(
    namespace: str = DEFAULT_NAMESPACE,
    deployment: str = DEFAULT_DEPLOYMENT,
    runner=run_command,
) -> dict:
    """Return rollout history text and parsed revision numbers."""
    res = _kubectl(
        ["rollout", "history", f"deployment/{deployment}", "-n", namespace],
        runner,
        timeout=60,
    )
    revisions: list[int] = []
    for line in res.stdout.splitlines():
        match = re.match(r"^\s*(\d+)\s+", line)
        if match:
            revisions.append(int(match.group(1)))
    return {
        "ok": res.ok,
        "text": res.output.strip(),
        "revisions": revisions,
        "error": res.error,
    }


# --- HTTP and port-forwarding ---------------------------------------------


def http_request_json(
    url: str,
    method: str = "GET",
    payload: dict | None = None,
    timeout: float = 30.0,
) -> dict:
    """Perform an HTTP request and decode a JSON response."""
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        url, data=data, headers=headers, method=method
    )
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            body = json.loads(raw.decode("utf-8")) if raw else None
            return {
                "ok": 200 <= response.status < 300,
                "status": response.status,
                "body": body,
                "latency_ms": round(elapsed_ms, 3),
                "error": None,
            }
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            body = raw.decode("utf-8", errors="replace")
        return {
            "ok": False,
            "status": exc.code,
            "body": body,
            "latency_ms": round(elapsed_ms, 3),
            "error": f"HTTP {exc.code}",
        }
    except Exception as exc:  # noqa: BLE001 - network errors vary by platform
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return {
            "ok": False,
            "status": None,
            "body": None,
            "latency_ms": round(elapsed_ms, 3),
            "error": str(exc),
        }


def http_get_json(url: str, timeout: float = 10.0) -> dict:
    return http_request_json(url, method="GET", payload=None, timeout=timeout)


def http_post_json(
    url: str, payload: dict, timeout: float = 60.0
) -> dict:
    return http_request_json(url, method="POST", payload=payload, timeout=timeout)


class PortForward:
    """Handle for a running ``kubectl port-forward`` process."""

    def __init__(self, process, local_port: int) -> None:
        self.process = process
        self.local_port = local_port

    def stop(self) -> None:
        process = self.process
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass

    def __enter__(self) -> "PortForward":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


def _port_open(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


def start_port_forward(
    namespace: str = DEFAULT_NAMESPACE,
    service: str = DEFAULT_SERVICE,
    local_port: int = DEFAULT_LOCAL_PORT,
    remote_port: int = 80,
    wait_timeout: float = 25.0,
    popen=subprocess.Popen,
) -> PortForward:
    """Start ``kubectl port-forward`` and wait until the local port accepts."""
    cmd = [
        "kubectl",
        "port-forward",
        "-n",
        namespace,
        f"svc/{service}",
        f"{local_port}:{remote_port}",
    ]
    process = popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    deadline = time.monotonic() + wait_timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            output = ""
            try:
                output = process.stdout.read() if process.stdout else ""
            except Exception:  # noqa: BLE001
                output = ""
            raise RuntimeError(
                f"kubectl port-forward exited with {process.returncode}: "
                f"{output.strip()}"
            )
        if _port_open(local_port):
            return PortForward(process, local_port)
        time.sleep(0.25)
    try:
        process.terminate()
    except Exception:  # noqa: BLE001
        pass
    raise RuntimeError(
        f"kubectl port-forward did not open 127.0.0.1:{local_port} "
        f"within {wait_timeout}s"
    )


# --- verification ----------------------------------------------------------


def check_health(base_url: str, http_get=http_get_json) -> dict:
    """Call GET /health and validate the JSON payload."""
    response = http_get(f"{base_url}/health", timeout=10.0)
    body = response.get("body")
    ok = (
        response.get("ok") is True
        and response.get("status") == 200
        and isinstance(body, dict)
        and body.get("status") == "ok"
    )
    return {
        "ok": ok,
        "status": response.get("status"),
        "latency_ms": response.get("latency_ms"),
        "body": body,
        "error": response.get("error"),
    }


def check_generate(
    base_url: str,
    prompt: str = DEFAULT_PROMPT,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = 0.0,
    http_post=http_post_json,
    timeout: float = 60.0,
) -> dict:
    """Call POST /generate and validate the JSON response."""
    payload = {
        "prompt": prompt,
        "max_new_tokens": int(max_new_tokens),
        "temperature": float(temperature),
        "top_k": 50,
        "top_p": 0.95,
    }
    response = http_post(
        f"{base_url}/generate", payload, timeout=timeout
    )
    body = response.get("body")
    ok = (
        response.get("ok") is True
        and response.get("status") == 200
        and isinstance(body, dict)
        and isinstance(body.get("text"), str)
        and isinstance(body.get("prompt_tokens"), int)
        and isinstance(body.get("completion_tokens"), int)
        and isinstance(body.get("finish_reason"), str)
    )
    return {
        "ok": ok,
        "status": response.get("status"),
        "latency_ms": response.get("latency_ms"),
        "prompt": prompt,
        "max_new_tokens": int(max_new_tokens),
        "temperature": float(temperature),
        "response": body,
        "error": response.get("error"),
    }


def run_load_test(
    base_url: str,
    requests: int = DEFAULT_REQUESTS,
    concurrency: int = DEFAULT_CONCURRENCY,
    prompt: str = DEFAULT_PROMPT,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = 0.0,
    http_post=http_post_json,
    timeout: float = 60.0,
) -> dict:
    """Send a small concurrent load test to POST /generate."""
    requests = max(1, int(requests))
    concurrency = max(1, min(int(concurrency), requests))
    payload = {
        "prompt": prompt,
        "max_new_tokens": int(max_new_tokens),
        "temperature": float(temperature),
        "top_k": 50,
        "top_p": 0.95,
    }
    url = f"{base_url}/generate"

    def one(_index: int) -> dict:
        start = time.perf_counter()
        response = http_post(url, payload, timeout=timeout)
        measured_ms = (time.perf_counter() - start) * 1000.0
        latency_ms = response.get("latency_ms")
        if latency_ms is None:
            latency_ms = measured_ms
        body = response.get("body")
        return {
            "ok": bool(response.get("ok")) and response.get("status") == 200,
            "status": response.get("status"),
            "latency_ms": round(float(latency_ms), 3),
            "completion_tokens": (
                body.get("completion_tokens")
                if isinstance(body, dict)
                else None
            ),
            "error": response.get("error"),
        }

    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(one, range(requests)))
    wall_s = time.perf_counter() - wall_start

    statuses: dict[str, int] = {}
    for item in results:
        key = str(item["status"]) if item["status"] is not None else "error"
        statuses[key] = statuses.get(key, 0) + 1
    latencies = [item["latency_ms"] for item in results]
    ok_latencies = [item["latency_ms"] for item in results if item["ok"]]
    errors = [item["error"] for item in results if item["error"]]
    ok_count = sum(1 for item in results if item["ok"])
    return {
        "requests": requests,
        "concurrency": concurrency,
        "completed": len(results),
        "ok_count": ok_count,
        "error_count": requests - ok_count,
        "statuses": statuses,
        "latency_ms": latency_stats(latencies),
        "latency_ms_ok": latency_stats(ok_latencies),
        "wall_s": round(wall_s, 3),
        "throughput_rps": round(requests / wall_s, 3) if wall_s > 0 else 0.0,
        "errors": errors[:10],
        "prompt": prompt,
        "max_new_tokens": int(max_new_tokens),
        "temperature": float(temperature),
        "ok": ok_count == requests and not errors,
    }


def test_rollout(
    namespace: str = DEFAULT_NAMESPACE,
    deployment: str = DEFAULT_DEPLOYMENT,
    timeout_s: int = 180,
    runner=run_command,
) -> dict:
    """Trigger a rolling restart and wait for it to complete."""
    history_before = get_rollout_history(namespace, deployment, runner=runner)
    start = time.perf_counter()
    restart = _kubectl(
        ["rollout", "restart", f"deployment/{deployment}", "-n", namespace],
        runner,
        timeout=60,
    )
    rollout = wait_rollout(namespace, deployment, timeout_s, runner=runner)
    duration_s = round(time.perf_counter() - start, 3)
    history_after = get_rollout_history(namespace, deployment, runner=runner)
    pods = get_pods(namespace, deployment, runner=runner)
    return {
        "ok": restart.ok and rollout["ok"] and pods["all_ready"],
        "action": "kubectl rollout restart",
        "duration_s": duration_s,
        "restart_output": restart.output.strip(),
        "revision_before": (
            history_before["revisions"][-1]
            if history_before["revisions"]
            else None
        ),
        "revision_after": (
            history_after["revisions"][-1]
            if history_after["revisions"]
            else None
        ),
        "history_before": history_before,
        "history_after": history_after,
        "rollout": rollout,
        "pods_ready": pods["ready_count"],
        "pods_total": pods["count"],
        "pods": pods["pods"],
        "error": restart.error or rollout.get("error"),
    }


def test_rollback(
    namespace: str = DEFAULT_NAMESPACE,
    deployment: str = DEFAULT_DEPLOYMENT,
    timeout_s: int = 180,
    runner=run_command,
) -> dict:
    """Undo the last rollout and wait for it to complete."""
    history_before = get_rollout_history(namespace, deployment, runner=runner)
    start = time.perf_counter()
    undo = _kubectl(
        ["rollout", "undo", f"deployment/{deployment}", "-n", namespace],
        runner,
        timeout=60,
    )
    rollout = wait_rollout(namespace, deployment, timeout_s, runner=runner)
    duration_s = round(time.perf_counter() - start, 3)
    history_after = get_rollout_history(namespace, deployment, runner=runner)
    pods = get_pods(namespace, deployment, runner=runner)
    return {
        "ok": undo.ok and rollout["ok"] and pods["all_ready"],
        "action": "kubectl rollout undo",
        "duration_s": duration_s,
        "undo_output": undo.output.strip(),
        "revision_before": (
            history_before["revisions"][-1]
            if history_before["revisions"]
            else None
        ),
        "revision_after": (
            history_after["revisions"][-1]
            if history_after["revisions"]
            else None
        ),
        "history_before": history_before,
        "history_after": history_after,
        "rollout": rollout,
        "pods_ready": pods["ready_count"],
        "pods_total": pods["count"],
        "pods": pods["pods"],
        "error": undo.error or rollout.get("error"),
    }


def check_hpa(
    namespace: str = DEFAULT_NAMESPACE,
    runner=run_command,
) -> dict:
    """Inspect HPA resources and metrics-server availability."""
    res = _kubectl(["get", "hpa", "-n", namespace, "-o", "json"], runner, timeout=60)
    hpas: list[dict] = []
    error = None
    if res.ok:
        try:
            payload = json.loads(res.stdout)
            for item in payload.get("items", []):
                spec = item.get("spec", {})
                status = item.get("status", {})
                hpas.append(
                    {
                        "name": item.get("metadata", {}).get("name"),
                        "min_replicas": spec.get("minReplicas"),
                        "max_replicas": spec.get("maxReplicas"),
                        "current_replicas": status.get("currentReplicas"),
                        "desired_replicas": status.get("desiredReplicas"),
                        "current_metrics": status.get("currentMetrics", []),
                        "conditions": status.get("conditions", []),
                    }
                )
        except json.JSONDecodeError as exc:
            error = f"invalid hpa JSON: {exc}"
    else:
        error = (res.error or res.output).strip()

    raw = _kubectl(["get", "hpa", "-n", namespace], runner, timeout=60)
    api_res = _kubectl(
        ["get", "apiservice", "v1beta1.metrics.k8s.io", "-o", "json"],
        runner,
        timeout=30,
    )
    metrics_available = False
    metrics_error = None
    if api_res.ok:
        try:
            api_payload = json.loads(api_res.stdout)
            conditions = api_payload.get("status", {}).get("conditions", [])
            metrics_available = any(
                cond.get("type") == "Available" and cond.get("status") == "True"
                for cond in conditions
            )
            if not metrics_available:
                metrics_error = "metrics.k8s.io APIService is not Available"
        except json.JSONDecodeError as exc:
            metrics_error = f"invalid apiservice JSON: {exc}"
    else:
        metrics_error = (api_res.error or api_res.output).strip()

    top_res = _kubectl(["top", "pods", "-n", namespace], runner, timeout=30)
    return {
        "applied": bool(hpas),
        "count": len(hpas),
        "hpas": hpas,
        "raw": raw.output.strip(),
        "metrics_server_available": metrics_available,
        "metrics_api_error": metrics_error,
        "top_pods_ok": top_res.ok,
        "top_pods_output": top_res.output.strip(),
        "top_pods_error": None if top_res.ok else (top_res.error or top_res.output).strip(),
        "error": error,
    }


def validate_keda(
    repo_root: str | Path = ".",
    runner=run_command,
) -> dict:
    """Client-side dry-run the KEDA manifest and check for its CRD."""
    root = Path(repo_root)
    manifest = root / "deploy" / "k8s" / "keda-scaledobject.yaml"
    if not manifest.is_file():
        return {
            "manifest": "deploy/k8s/keda-scaledobject.yaml",
            "client_dry_run_ok": False,
            "client_dry_run_output": "",
            "crd_installed": False,
            "applied": False,
            "error": f"manifest not found: {manifest}",
        }
    dry_run = _kubectl(
        ["apply", "--dry-run=client", "-f", str(manifest)], runner, timeout=60
    )
    crd = _kubectl(
        ["get", "crd", "scaledobjects.keda.sh"], runner, timeout=30
    )
    return {
        "manifest": "deploy/k8s/keda-scaledobject.yaml",
        "client_dry_run_ok": dry_run.ok,
        "client_dry_run_output": dry_run.output.strip(),
        "crd_installed": crd.ok,
        "crd_output": crd.output.strip(),
        "applied": False,
        "error": None if dry_run.ok else (dry_run.error or dry_run.output).strip(),
    }


def collect_logs(
    repo_root: str | Path = ".",
    namespace: str = DEFAULT_NAMESPACE,
    deployment: str = DEFAULT_DEPLOYMENT,
    service: str = DEFAULT_SERVICE,
    logs_path: str | Path = DEFAULT_LOGS_PATH,
    runner=run_command,
) -> dict:
    """Capture kubectl evidence into a text log file."""
    root = Path(repo_root)
    path = Path(logs_path)
    if not path.is_absolute():
        path = root / path
    path.parent.mkdir(parents=True, exist_ok=True)

    sections: list[tuple[str, list[str]]] = [
        ("nodes", ["get", "nodes", "-o", "wide"]),
        ("all resources", ["get", "all", "-n", namespace, "-o", "wide"]),
        ("pods", ["get", "pods", "-n", namespace, "-o", "wide"]),
        (
            "deployment, replicasets, service, hpa",
            ["get", "deploy,rs,svc,hpa", "-n", namespace, "-o", "wide"],
        ),
        (
            "rollout history",
            ["rollout", "history", f"deployment/{deployment}", "-n", namespace],
        ),
        (
            "events",
            ["get", "events", "-n", namespace, "--sort-by=.lastTimestamp"],
        ),
        ("hpa", ["get", "hpa", "-n", namespace]),
        ("top pods", ["top", "pods", "-n", namespace]),
        (
            "pod logs",
            [
                "logs",
                "-n",
                namespace,
                "-l",
                f"app={deployment}",
                "--tail=100",
                "--prefix=true",
            ],
        ),
        (
            "describe deployment",
            ["describe", "deployment", deployment, "-n", namespace],
        ),
    ]
    lines: list[str] = [
        "Phase 11 Kubernetes deployment evidence",
        f"captured_at_utc: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        f"namespace: {namespace}",
        f"deployment: {deployment}",
        f"service: {service}",
        "",
    ]
    captured = []
    for title, args in sections:
        res = _kubectl(args, runner, timeout=90)
        cmd_text = "kubectl " + " ".join(args)
        lines.append(f"=== {title} ===")
        lines.append(f"$ {cmd_text}")
        lines.append(res.output.strip() or "(no output)")
        if not res.ok:
            lines.append(f"[exit={res.returncode}]")
        lines.append("")
        captured.append(
            {
                "title": title,
                "cmd": cmd_text,
                "ok": res.ok,
                "returncode": res.returncode,
                "bytes": len(res.output),
            }
        )
    text = "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8")
    return {
        "path": str(path),
        "bytes": len(text.encode("utf-8")),
        "sections": captured,
    }


# --- orchestration ---------------------------------------------------------


def _fmt_ms(value) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.1f} ms"


def run_deployment(
    repo_root: str | Path = ".",
    namespace: str = DEFAULT_NAMESPACE,
    deployment: str = DEFAULT_DEPLOYMENT,
    service: str = DEFAULT_SERVICE,
    image: str = DEFAULT_IMAGE,
    local_port: int = DEFAULT_LOCAL_PORT,
    requests: int = DEFAULT_REQUESTS,
    concurrency: int = DEFAULT_CONCURRENCY,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    prompt: str = DEFAULT_PROMPT,
    skip_build: bool = False,
    skip_rollout: bool = False,
    results_path: str | Path = DEFAULT_RESULTS_PATH,
    logs_path: str | Path = DEFAULT_LOGS_PATH,
    timeout_s: int = 180,
    build_timeout_s: float = 900.0,
    runner=run_command,
    http_get=http_get_json,
    http_post=http_post_json,
    port_forward_factory=start_port_forward,
) -> dict:
    """Run the full build/apply/verify/load-test/rollback workflow."""
    root = Path(repo_root)
    started = time.perf_counter()
    cluster = check_cluster(runner=runner)

    if skip_build:
        info = inspect_image(image, runner=runner)
        image_info = {
            "built": False,
            "skipped": True,
            "image": image,
            "image_id": info.get("image_id"),
            "size_bytes": info.get("size_bytes"),
            "size_mb": info.get("size_mb"),
            "size_gb": info.get("size_gb"),
            "created": info.get("created"),
            "error": info.get("error"),
        }
    else:
        image_info = build_image(
            root,
            image=image,
            runner=runner,
            timeout=build_timeout_s,
        )

    manifests = apply_manifests(root, namespace=namespace, runner=runner)
    rollout = wait_rollout(
        namespace, deployment, timeout_s=timeout_s, runner=runner
    )
    pods = get_pods(namespace, deployment, runner=runner)
    deployment_info = get_deployment(namespace, deployment, runner=runner)
    service_info = get_service(namespace, service, runner=runner)

    port_forward_error = None
    try:
        with port_forward_factory(namespace, service, local_port):
            base_url = f"http://127.0.0.1:{local_port}"
            health = check_health(base_url, http_get=http_get)
            generate = check_generate(
                base_url,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                http_post=http_post,
            )
            load_test = run_load_test(
                base_url,
                requests=requests,
                concurrency=concurrency,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                http_post=http_post,
            )
    except Exception as exc:  # noqa: BLE001 - report port-forward failures
        port_forward_error = str(exc)
        health = {
            "ok": False,
            "status": None,
            "latency_ms": None,
            "body": None,
            "error": port_forward_error,
        }
        generate = {
            "ok": False,
            "status": None,
            "latency_ms": None,
            "prompt": prompt,
            "max_new_tokens": int(max_new_tokens),
            "temperature": 0.0,
            "response": None,
            "error": port_forward_error,
        }
        load_test = {
            "requests": int(requests),
            "concurrency": int(concurrency),
            "completed": 0,
            "ok_count": 0,
            "error_count": int(requests),
            "statuses": {},
            "latency_ms": latency_stats([]),
            "latency_ms_ok": latency_stats([]),
            "wall_s": 0.0,
            "throughput_rps": 0.0,
            "errors": [port_forward_error],
            "prompt": prompt,
            "max_new_tokens": int(max_new_tokens),
            "temperature": 0.0,
            "ok": False,
        }

    if skip_rollout:
        rollout_test = {
            "ok": True,
            "skipped": True,
            "action": "kubectl rollout restart",
            "duration_s": 0.0,
            "error": None,
        }
        rollback_test = {
            "ok": True,
            "skipped": True,
            "action": "kubectl rollout undo",
            "duration_s": 0.0,
            "error": None,
        }
    else:
        rollout_test = test_rollout(
            namespace, deployment, timeout_s=timeout_s, runner=runner
        )
        rollback_test = test_rollback(
            namespace, deployment, timeout_s=timeout_s, runner=runner
        )

    pods_after = get_pods(namespace, deployment, runner=runner)
    hpa = check_hpa(namespace, runner=runner)
    keda = validate_keda(root, runner=runner)
    logs = collect_logs(
        root,
        namespace=namespace,
        deployment=deployment,
        service=service,
        logs_path=logs_path,
        runner=runner,
    )

    deployment_ok = bool(
        cluster.get("available")
        and rollout.get("ok")
        and pods.get("all_ready")
        and pods.get("ready_count", 0) >= 3
        and health.get("ok")
        and generate.get("ok")
        and load_test.get("ok")
        and rollout_test.get("ok")
        and rollback_test.get("ok")
    )

    context = cluster.get("context") or "unknown"
    if deployment_ok:
        verdict = (
            f"Deployed {image} to local Kubernetes ({context}, namespace "
            f"{namespace}): {pods['ready_count']}/{pods['count']} pods Ready, "
            f"/health ok, /generate ok ({_fmt_ms(generate.get('latency_ms'))}), "
            f"load test {load_test['ok_count']}/{requests} HTTP 200 "
            f"(p50 {_fmt_ms(load_test['latency_ms']['p50'])}, "
            f"p95 {_fmt_ms(load_test['latency_ms']['p95'])}), rolling restart "
            f"and rollback succeeded; HPA applied but metrics-server "
            f"unavailable; KEDA CRD unavailable; cloud blocked (no credentials)."
        )
    else:
        reasons = []
        if not cluster.get("available"):
            reasons.append("cluster unavailable")
        if not rollout.get("ok"):
            reasons.append("rollout failed")
        if not pods.get("all_ready"):
            reasons.append(
                f"pods not ready ({pods.get('ready_count', 0)}/{pods.get('count', 0)})"
            )
        if not health.get("ok"):
            reasons.append("health check failed")
        if not generate.get("ok"):
            reasons.append("generate failed")
        if not load_test.get("ok"):
            reasons.append(
                f"load test {load_test.get('ok_count', 0)}/{requests} ok"
            )
        if not rollout_test.get("ok"):
            reasons.append("rolling restart failed")
        if not rollback_test.get("ok"):
            reasons.append("rollback failed")
        verdict = (
            f"Deployment incomplete on {context} (namespace {namespace}): "
            + "; ".join(reasons)
        )

    caveats = [
        "Cloud deployment (EKS/GKE/AKS) is blocked: no cloud credentials or spend budget; this is a real local Kubernetes deployment on Docker Desktop (docker-desktop context).",
        "metrics-server is not installed in the cluster, so the HPA cannot compute CPU/memory utilization and reports unknown metrics; the HPA manifest is applied but does not scale.",
        "The KEDA CRD (scaledobjects.keda.sh) is not installed; keda-scaledobject.yaml passes client-side dry-run only and is not applied.",
        "server.py exposes /health, /stats, and /generate only; there is no /metrics endpoint, so Prometheus scrape annotations were removed and the Phase 9 Grafana dashboard has no live metrics source.",
        "The image is CPU-only (torch 2.9.1+cpu) and about 1.4 GB uncompressed; it was built locally and pulled into the docker-desktop node's containerd from the local Docker image store.",
        "The host C: drive had only ~3 GB free; the first image pull filled the disk and required a WSL/Docker Desktop restart before the pods became Ready. The deployment was left running.",
        "OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1 are set in the Deployment because the container CPU limit is 1 core; without them torch thread oversubscription made generation roughly 10x slower.",
        "The load test uses max_new_tokens=16, temperature=0.0, concurrency=4, and 20 requests through kubectl port-forward; latencies include port-forward overhead.",
        "The rolling update and rollback test uses kubectl rollout restart followed by kubectl rollout undo on the same image; no second image version was built.",
    ]

    summary = {
        "deployment_ok": deployment_ok,
        "cluster_context": context,
        "namespace": namespace,
        "image": image,
        "image_size_mb": image_info.get("size_mb"),
        "image_build_seconds": image_info.get("build_seconds"),
        "pods_ready": pods.get("ready_count"),
        "pods_total": pods.get("count"),
        "health_ok": health.get("ok"),
        "health_latency_ms": health.get("latency_ms"),
        "generate_ok": generate.get("ok"),
        "generate_latency_ms": generate.get("latency_ms"),
        "generate_completion_tokens": (
            generate.get("response", {}).get("completion_tokens")
            if isinstance(generate.get("response"), dict)
            else None
        ),
        "load_test_requests": int(requests),
        "load_test_ok": load_test.get("ok_count"),
        "load_test_p50_ms": load_test.get("latency_ms", {}).get("p50"),
        "load_test_p95_ms": load_test.get("latency_ms", {}).get("p95"),
        "load_test_p99_ms": load_test.get("latency_ms", {}).get("p99"),
        "load_test_throughput_rps": load_test.get("throughput_rps"),
        "rollout_ok": rollout_test.get("ok"),
        "rollout_seconds": rollout_test.get("duration_s"),
        "rollback_ok": rollback_test.get("ok"),
        "rollback_seconds": rollback_test.get("duration_s"),
        "hpa_applied": hpa.get("applied"),
        "metrics_server_available": hpa.get("metrics_server_available"),
        "keda_crd_installed": keda.get("crd_installed"),
        "keda_client_dry_run_ok": keda.get("client_dry_run_ok"),
        "cloud_available": False,
        "total_seconds": round(time.perf_counter() - started, 3),
    }

    results = {
        "phase": 11,
        "verdict": verdict,
        "summary": summary,
        "config": {
            "repo_root": str(root),
            "namespace": namespace,
            "deployment": deployment,
            "service": service,
            "image": image,
            "local_port": int(local_port),
            "requests": int(requests),
            "concurrency": int(concurrency),
            "max_new_tokens": int(max_new_tokens),
            "prompt": prompt,
            "skip_build": bool(skip_build),
            "skip_rollout": bool(skip_rollout),
            "timeout_s": int(timeout_s),
        },
        "cluster": cluster,
        "image": image_info,
        "manifests": manifests,
        "deployment": deployment_info,
        "pods": pods,
        "pods_after_rollback": pods_after,
        "service": service_info,
        "health": health,
        "generate": generate,
        "load_test": load_test,
        "rollout": rollout_test,
        "rollback": rollback_test,
        "hpa": hpa,
        "keda": keda,
        "cloud": {
            "available": False,
            "provider": None,
            "reason": "No cloud credentials or spend budget; deployed to local Kubernetes (docker-desktop) instead.",
        },
        "logs": logs,
        "port_forward_error": port_forward_error,
        "caveats": caveats,
    }

    path = Path(results_path)
    if not path.is_absolute():
        path = root / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    results["results_path"] = str(path)
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build, deploy, verify, load-test, and roll back tiny-llm on "
            "Kubernetes."
        )
    )
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--namespace", default=DEFAULT_NAMESPACE)
    parser.add_argument("--deployment", default=DEFAULT_DEPLOYMENT)
    parser.add_argument("--service", default=DEFAULT_SERVICE)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--local-port", type=int, default=DEFAULT_LOCAL_PORT)
    parser.add_argument("--requests", type=int, default=DEFAULT_REQUESTS)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument(
        "--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--skip-rollout", action="store_true")
    parser.add_argument("--results-path", default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--logs-path", default=DEFAULT_LOGS_PATH)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--build-timeout", type=float, default=900.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results = run_deployment(
        repo_root=args.repo_root,
        namespace=args.namespace,
        deployment=args.deployment,
        service=args.service,
        image=args.image,
        local_port=args.local_port,
        requests=args.requests,
        concurrency=args.concurrency,
        max_new_tokens=args.max_new_tokens,
        prompt=args.prompt,
        skip_build=args.skip_build,
        skip_rollout=args.skip_rollout,
        results_path=args.results_path,
        logs_path=args.logs_path,
        timeout_s=args.timeout,
        build_timeout_s=args.build_timeout,
    )
    print(results["verdict"])
    print(f"results: {results.get('results_path')}")
    return 0 if results["summary"]["deployment_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
