"""Tests for Phase 11 Kubernetes deployment automation (mocked, no cluster)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "src" / "tiny_llm" / "k8s_deploy.py"
)
_SPEC = importlib.util.spec_from_file_location("tiny_llm_k8s_deploy", _MODULE_PATH)
kd = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
sys.modules["tiny_llm_k8s_deploy"] = kd
_SPEC.loader.exec_module(kd)

CommandResult = kd.CommandResult
apply_manifests = kd.apply_manifests
build_image = kd.build_image
build_parser = kd.build_parser
check_cluster = kd.check_cluster
check_generate = kd.check_generate
check_health = kd.check_health
check_hpa = kd.check_hpa
collect_logs = kd.collect_logs
get_pods = kd.get_pods
get_rollout_history = kd.get_rollout_history
inspect_image = kd.inspect_image
latency_stats = kd.latency_stats
percentile = kd.percentile
run_deployment = kd.run_deployment
run_load_test = kd.run_load_test
stage_build_context = kd.stage_build_context
rollout_test = kd.test_rollout
rollback_test = kd.test_rollback
validate_keda = kd.validate_keda
wait_rollout = kd.wait_rollout


def _result(cmd, stdout="", stderr="", rc=0, duration=0.01):
    return CommandResult(
        cmd=list(cmd),
        returncode=rc,
        stdout=stdout,
        stderr=stderr,
        duration_s=duration,
    )


class FakeRunner:
    """Match commands by predicate and return canned CommandResults."""

    def __init__(self, handlers=None):
        self.handlers = list(handlers or [])
        self.calls = []

    def __call__(self, cmd, timeout=120.0, cwd=None, env=None):
        self.calls.append(list(cmd))
        for predicate, response in self.handlers:
            if predicate(cmd):
                if callable(response):
                    return response(cmd)
                return response
        return _result(cmd)


def _has(*tokens):
    def predicate(cmd):
        return all(token in cmd for token in tokens)

    return predicate


def _make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "src" / "tiny_llm").mkdir(parents=True)
    (repo / "src" / "tiny_llm" / "__init__.py").write_text("x = 1\n")
    (repo / "src" / "tiny_llm" / "server.py").write_text("y = 2\n")
    (repo / "src" / "tiny_llm" / "__pycache__").mkdir()
    (repo / "src" / "tiny_llm" / "__pycache__" / "junk.pyc").write_bytes(b"junk")
    (repo / "checkpoints" / "phase2" / "clean").mkdir(parents=True)
    (repo / "checkpoints" / "phase2" / "clean" / "best.pt").write_bytes(b"ckpt")
    (repo / "data" / "phase2").mkdir(parents=True)
    (repo / "data" / "phase2" / "tokenizer.json").write_text("{}")
    (repo / "data" / "phase7" / "corpus").mkdir(parents=True)
    (repo / "data" / "phase7" / "corpus" / "story_001.txt").write_text("story")
    (repo / "deploy" / "k8s").mkdir(parents=True)
    for name in (
        "namespace.yaml",
        "deployment.yaml",
        "service.yaml",
        "hpa.yaml",
        "keda-scaledobject.yaml",
    ):
        (repo / "deploy" / "k8s" / name).write_text("apiVersion: v1\n")
    (repo / "deploy" / "Dockerfile").write_text("FROM python:3.12-slim\n")
    return repo


def _node_json(ready=True):
    return json.dumps(
        {
            "items": [
                {
                    "metadata": {"name": "desktop-control-plane"},
                    "status": {
                        "conditions": [
                            {"type": "Ready", "status": "True" if ready else "False"}
                        ],
                        "nodeInfo": {
                            "kubeletVersion": "v1.34.3",
                            "containerRuntimeVersion": "containerd://2.2.0",
                            "osImage": "Debian GNU/Linux 12",
                        },
                        "addresses": [
                            {"type": "InternalIP", "address": "172.20.0.5"}
                        ],
                    },
                }
            ]
        }
    )


def _pods_json(ready_count=3, total=3):
    items = []
    for index in range(total):
        ready = index < ready_count
        items.append(
            {
                "metadata": {"name": f"tiny-llm-gateway-pod-{index}"},
                "spec": {
                    "nodeName": "desktop-control-plane",
                    "containers": [{"image": "tiny-llm:1.0.0"}],
                },
                "status": {
                    "phase": "Running",
                    "podIP": f"10.244.0.{20 + index}",
                    "containerStatuses": [
                        {
                            "ready": ready,
                            "restartCount": 0,
                        }
                    ],
                },
            }
        )
    return json.dumps({"items": items})


def _hpa_json():
    return json.dumps(
        {
            "items": [
                {
                    "metadata": {"name": "tiny-llm-gateway"},
                    "spec": {"minReplicas": 2, "maxReplicas": 10},
                    "status": {
                        "currentReplicas": 3,
                        "desiredReplicas": 3,
                        "currentMetrics": [],
                        "conditions": [],
                    },
                }
            ]
        }
    )


# --- stats -----------------------------------------------------------------


def test_percentile_and_latency_stats():
    assert percentile([], 0.5) == 0.0
    assert percentile([7.0], 0.95) == 7.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == pytest.approx(2.5)
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.95) == pytest.approx(3.85)
    stats = latency_stats([10.0, 20.0, 30.0, 40.0, 50.0])
    assert stats["count"] == 5
    assert stats["mean"] == 30.0
    assert stats["p50"] == 30.0
    assert stats["p95"] == pytest.approx(48.0)
    assert stats["min"] == 10.0
    assert stats["max"] == 50.0
    assert latency_stats([])["count"] == 0


# --- build context and image ----------------------------------------------


def test_stage_build_context_copies_only_needed_files(tmp_path):
    repo = _make_repo(tmp_path)
    dest = tmp_path / "ctx"
    info = stage_build_context(repo, dest)
    assert (dest / "src" / "tiny_llm" / "server.py").is_file()
    assert not (dest / "src" / "tiny_llm" / "__pycache__").exists()
    assert (dest / "checkpoints" / "phase2" / "clean" / "best.pt").is_file()
    assert (dest / "data" / "phase2" / "tokenizer.json").is_file()
    assert (dest / "data" / "phase7" / "corpus" / "story_001.txt").is_file()
    assert info["files"] == 5
    assert info["bytes"] > 0


def test_stage_build_context_missing_file(tmp_path):
    repo = _make_repo(tmp_path)
    (repo / "checkpoints" / "phase2" / "clean" / "best.pt").unlink()
    with pytest.raises(FileNotFoundError):
        stage_build_context(repo, tmp_path / "ctx")


def test_build_image_success(tmp_path):
    repo = _make_repo(tmp_path)
    inspect_payload = json.dumps(
        [
            {
                "Id": "sha256:abc",
                "Size": 1_450_000_000,
                "Created": "2026-12-24T00:00:00Z",
                "Architecture": "amd64",
                "Os": "linux",
            }
        ]
    )
    runner = FakeRunner(
        [
            (_has("docker", "build"), _result(["docker"], "built", duration=12.5)),
            (
                _has("docker", "image", "inspect"),
                _result(["docker"], inspect_payload),
            ),
        ]
    )
    info = build_image(repo, image="tiny-llm:1.0.0", runner=runner)
    assert info["built"] is True
    assert info["image"] == "tiny-llm:1.0.0"
    assert info["image_id"] == "sha256:abc"
    assert info["size_bytes"] == 1_450_000_000
    assert info["size_mb"] == pytest.approx(1382.83, abs=0.1)
    assert info["build_seconds"] == 12.5
    build_calls = [c for c in runner.calls if c[:2] == ["docker", "build"]]
    assert len(build_calls) == 1
    assert "-t" in build_calls[0]
    assert "tiny-llm:1.0.0" in build_calls[0]


def test_build_image_failure(tmp_path):
    repo = _make_repo(tmp_path)
    runner = FakeRunner(
        [
            (
                _has("docker", "build"),
                _result(["docker"], stderr="boom", rc=1, duration=3.0),
            )
        ]
    )
    info = build_image(repo, runner=runner)
    assert info["built"] is False
    assert "boom" in info["error"]
    assert info["build_seconds"] == 3.0


def test_inspect_image_missing():
    runner = FakeRunner(
        [(_has("docker", "image", "inspect"), _result(["docker"], "no such image", rc=1))]
    )
    info = inspect_image("tiny-llm:1.0.0", runner=runner)
    assert info["available"] is False
    assert "no such image" in info["error"]


# --- cluster and workloads -------------------------------------------------


def test_check_cluster_ready():
    runner = FakeRunner(
        [
            (_has("config", "current-context"), _result(["kubectl"], "docker-desktop\n")),
            (_has("get", "nodes", "-o", "json"), _result(["kubectl"], _node_json(True))),
        ]
    )
    cluster = check_cluster(runner=runner)
    assert cluster["available"] is True
    assert cluster["context"] == "docker-desktop"
    assert cluster["node_count"] == 1
    assert cluster["ready_nodes"] == 1
    assert cluster["all_ready"] is True
    assert cluster["nodes"][0]["kubelet_version"] == "v1.34.3"


def test_check_cluster_unavailable():
    runner = FakeRunner(
        [
            (_has("config", "current-context"), _result(["kubectl"], "docker-desktop\n")),
            (
                _has("get", "nodes", "-o", "json"),
                _result(["kubectl"], stderr="connection refused", rc=1),
            ),
        ]
    )
    cluster = check_cluster(runner=runner)
    assert cluster["available"] is False
    assert cluster["context"] == "docker-desktop"
    assert "connection refused" in cluster["error"]


def test_get_pods_ready_counts():
    runner = FakeRunner(
        [(_has("get", "pods", "-o", "json"), _result(["kubectl"], _pods_json(3, 3)))]
    )
    pods = get_pods(runner=runner)
    assert pods["count"] == 3
    assert pods["ready_count"] == 3
    assert pods["all_ready"] is True
    assert pods["pods"][0]["ready_containers"] == "1/1"

    runner2 = FakeRunner(
        [(_has("get", "pods", "-o", "json"), _result(["kubectl"], _pods_json(2, 3)))]
    )
    pods2 = get_pods(runner=runner2)
    assert pods2["ready_count"] == 2
    assert pods2["all_ready"] is False


def test_get_pods_excludes_terminating():
    payload = json.loads(_pods_json(3, 3))
    terminating = json.loads(_pods_json(1, 1))["items"][0]
    terminating["metadata"]["name"] = "tiny-llm-gateway-old-terminating"
    terminating["metadata"]["deletionTimestamp"] = "2026-12-24T17:00:00Z"
    payload["items"].append(terminating)
    runner = FakeRunner(
        [(_has("get", "pods", "-o", "json"), _result(["kubectl"], json.dumps(payload)))]
    )
    pods = get_pods(runner=runner)
    assert pods["count"] == 3
    assert pods["ready_count"] == 3
    assert pods["all_ready"] is True
    assert pods["terminating_count"] == 1
    assert any(pod["terminating"] for pod in pods["pods"])


def test_apply_manifests(tmp_path):
    repo = _make_repo(tmp_path)
    runner = FakeRunner(
        [(_has("kubectl", "apply", "-f"), _result(["kubectl"], "configured"))]
    )
    result = apply_manifests(repo, runner=runner)
    assert result["applied"] is True
    assert len(result["files"]) == 4
    assert all(item["ok"] for item in result["files"])
    assert len(runner.calls) == 4


def test_apply_manifests_missing_file(tmp_path):
    repo = _make_repo(tmp_path)
    (repo / "deploy" / "k8s" / "service.yaml").unlink()
    runner = FakeRunner()
    result = apply_manifests(repo, runner=runner)
    assert result["applied"] is False
    missing = [f for f in result["files"] if not f["ok"]]
    assert len(missing) == 1
    assert "manifest not found" in missing[0]["error"]


def test_wait_rollout_success_and_failure():
    ok_runner = FakeRunner(
        [
            (
                _has("rollout", "status"),
                _result(["kubectl"], "successfully rolled out", duration=4.2),
            )
        ]
    )
    ok = wait_rollout(runner=ok_runner)
    assert ok["ok"] is True
    assert ok["duration_s"] == 4.2

    bad_runner = FakeRunner(
        [
            (
                _has("rollout", "status"),
                _result(["kubectl"], stderr="timed out", rc=1),
            )
        ]
    )
    bad = wait_rollout(runner=bad_runner)
    assert bad["ok"] is False
    assert "timed out" in bad["output"]


# --- HTTP checks and load test --------------------------------------------


def test_check_health_ok_and_failure():
    def good_get(url, timeout=10.0):
        return {
            "ok": True,
            "status": 200,
            "body": {"status": "ok", "max_batch_size": 8, "block_size": 128},
            "latency_ms": 3.5,
            "error": None,
        }

    health = check_health("http://127.0.0.1:18000", http_get=good_get)
    assert health["ok"] is True
    assert health["latency_ms"] == 3.5
    assert health["body"]["max_batch_size"] == 8

    def bad_get(url, timeout=10.0):
        return {
            "ok": False,
            "status": 503,
            "body": {"error": "down"},
            "latency_ms": 1.0,
            "error": "HTTP 503",
        }

    bad = check_health("http://127.0.0.1:18000", http_get=bad_get)
    assert bad["ok"] is False
    assert bad["status"] == 503


def test_check_generate_ok_and_failure():
    def good_post(url, payload, timeout=60.0):
        assert payload["prompt"] == "Once upon a time"
        assert payload["temperature"] == 0.0
        return {
            "ok": True,
            "status": 200,
            "body": {
                "text": "hello",
                "prompt_tokens": 4,
                "completion_tokens": 16,
                "finish_reason": "length",
            },
            "latency_ms": 42.0,
            "error": None,
        }

    gen = check_generate("http://127.0.0.1:18000", http_post=good_post)
    assert gen["ok"] is True
    assert gen["latency_ms"] == 42.0
    assert gen["response"]["completion_tokens"] == 16

    def bad_post(url, payload, timeout=60.0):
        return {
            "ok": False,
            "status": 400,
            "body": {"error": "bad"},
            "latency_ms": 2.0,
            "error": "HTTP 400",
        }

    bad = check_generate("http://127.0.0.1:18000", http_post=bad_post)
    assert bad["ok"] is False
    assert bad["status"] == 400


def test_run_load_test_deterministic():
    latencies = [10.0 + index for index in range(20)]

    def fake_post(url, payload, timeout=60.0):
        index = int(payload["prompt"].split()[-1])
        return {
            "ok": True,
            "status": 200,
            "body": {"completion_tokens": 16},
            "latency_ms": latencies[index],
            "error": None,
        }

    result = run_load_test(
        "http://127.0.0.1:18000",
        requests=20,
        concurrency=4,
        prompt="request 0",
        http_post=fake_post,
    )
    # All requests share the same prompt, so every call returns latency 10.0.
    assert result["requests"] == 20
    assert result["ok_count"] == 20
    assert result["error_count"] == 0
    assert result["statuses"] == {"200": 20}
    assert result["latency_ms"]["p50"] == 10.0
    assert result["latency_ms"]["p95"] == 10.0
    assert result["ok"] is True


def test_run_load_test_mixed_statuses():
    counter = {"n": 0}

    def fake_post(url, payload, timeout=60.0):
        counter["n"] += 1
        if counter["n"] % 5 == 0:
            return {
                "ok": False,
                "status": 500,
                "body": {"error": "boom"},
                "latency_ms": 50.0,
                "error": "HTTP 500",
            }
        return {
            "ok": True,
            "status": 200,
            "body": {"completion_tokens": 8},
            "latency_ms": 10.0,
            "error": None,
        }

    result = run_load_test(
        "http://127.0.0.1:18000",
        requests=10,
        concurrency=1,
        http_post=fake_post,
    )
    assert result["ok_count"] == 8
    assert result["error_count"] == 2
    assert result["statuses"] == {"200": 8, "500": 2}
    assert result["ok"] is False
    assert len(result["errors"]) == 2


# --- rollout, rollback, HPA, KEDA -----------------------------------------


def test_rollout_and_rollback_stateful():
    state = {"revision": 2}

    def history(cmd):
        lines = ["deployment.apps/tiny-llm-gateway", "REVISION  CHANGE-CAUSE"]
        for rev in range(1, state["revision"] + 1):
            lines.append(f"{rev}         <none>")
        return _result(cmd, "\n".join(lines) + "\n")

    def restart(cmd):
        state["revision"] += 1
        return _result(cmd, "deployment.apps/tiny-llm-gateway restarted")

    def undo(cmd):
        state["revision"] += 1
        return _result(cmd, "deployment.apps/tiny-llm-gateway rolled back")

    runner = FakeRunner(
        [
            (_has("rollout", "history"), history),
            (_has("rollout", "restart"), restart),
            (_has("rollout", "undo"), undo),
            (_has("rollout", "status"), _result(["kubectl"], "successfully rolled out")),
            (_has("get", "pods", "-o", "json"), _result(["kubectl"], _pods_json(3, 3))),
        ]
    )
    rollout = rollout_test(runner=runner)
    assert rollout["ok"] is True
    assert rollout["revision_before"] == 2
    assert rollout["revision_after"] == 3
    assert rollout["pods_ready"] == 3

    rollback = rollback_test(runner=runner)
    assert rollback["ok"] is True
    assert rollback["revision_before"] == 3
    assert rollback["revision_after"] == 4
    assert rollback["pods_ready"] == 3


def test_get_rollout_history_parses_revisions():
    runner = FakeRunner(
        [
            (
                _has("rollout", "history"),
                _result(
                    ["kubectl"],
                    "deployment.apps/x\nREVISION  CHANGE-CAUSE\n1  <none>\n2  <none>\n",
                ),
            )
        ]
    )
    history = get_rollout_history(runner=runner)
    assert history["ok"] is True
    assert history["revisions"] == [1, 2]


def test_check_hpa_metrics_unavailable():
    runner = FakeRunner(
        [
            (_has("get", "hpa", "-o", "json"), _result(["kubectl"], _hpa_json())),
            (
                _has("get", "hpa"),
                _result(["kubectl"], "NAME  REFERENCE  TARGETS  MINPODS  MAXPODS  REPLICAS"),
            ),
            (
                _has("get", "apiservice"),
                _result(["kubectl"], "Error from server (NotFound)", rc=1),
            ),
            (
                _has("top", "pods"),
                _result(["kubectl"], "error: Metrics API not available", rc=1),
            ),
        ]
    )
    hpa = check_hpa(runner=runner)
    assert hpa["applied"] is True
    assert hpa["count"] == 1
    assert hpa["hpas"][0]["min_replicas"] == 2
    assert hpa["metrics_server_available"] is False
    assert hpa["top_pods_ok"] is False
    assert "Metrics API not available" in hpa["top_pods_error"]


def test_validate_keda_crd_missing(tmp_path):
    repo = _make_repo(tmp_path)
    runner = FakeRunner(
        [
            (
                _has("apply", "--dry-run=client"),
                _result(
                    ["kubectl"],
                    'error: resource mapping not found for name: "tiny-llm-gateway" '
                    'from "keda-scaledobject.yaml": no matches for kind "ScaledObject" '
                    'in version "keda.sh/v1alpha1"',
                    rc=1,
                ),
            ),
            (
                _has("get", "crd", "scaledobjects.keda.sh"),
                _result(["kubectl"], 'Error from server (NotFound)', rc=1),
            ),
        ]
    )
    keda = validate_keda(repo, runner=runner)
    assert keda["client_dry_run_ok"] is False
    assert keda["crd_installed"] is False
    assert keda["applied"] is False
    assert "no matches for kind" in keda["client_dry_run_output"]


# --- logs and orchestration ------------------------------------------------


def test_collect_logs_writes_file(tmp_path):
    repo = _make_repo(tmp_path)
    runner = FakeRunner(
        [
            (_has("get", "pods", "-o", "wide"), _result(["kubectl"], "pod-a 1/1 Running")),
            (_has("logs"), _result(["kubectl"], "tiny-llm server listening")),
            (_has("get", "events"), _result(["kubectl"], "Normal Scheduled pod-a")),
        ]
    )
    info = collect_logs(repo, logs_path="reports/logs.txt", runner=runner)
    path = Path(info["path"])
    assert path.is_file()
    text = path.read_text(encoding="utf-8")
    assert "=== pods ===" in text
    assert "=== events ===" in text
    assert "tiny-llm server listening" in text
    assert info["bytes"] > 0
    assert len(info["sections"]) == 10


class _FakePortForward:
    def __init__(self, error=None):
        self.error = error
        self.entered = False
        self.exited = False

    def __enter__(self):
        if self.error:
            raise RuntimeError(self.error)
        self.entered = True
        return self

    def __exit__(self, exc_type, exc, tb):
        self.exited = True


def _deployment_runner():
    inspect_payload = json.dumps(
        [{"Id": "sha256:abc", "Size": 1_450_000_000, "Created": "2026-12-24T00:00:00Z"}]
    )
    return FakeRunner(
        [
            (_has("config", "current-context"), _result(["kubectl"], "docker-desktop\n")),
            (_has("get", "nodes", "-o", "json"), _result(["kubectl"], _node_json(True))),
            (_has("get", "nodes", "-o", "wide"), _result(["kubectl"], "desktop-control-plane Ready")),
            (_has("docker", "image", "inspect"), _result(["docker"], inspect_payload)),
            (_has("kubectl", "apply", "-f"), _result(["kubectl"], "configured")),
            (_has("rollout", "status"), _result(["kubectl"], "successfully rolled out")),
            (_has("rollout", "history"), _result(["kubectl"], "REVISION  CHANGE-CAUSE\n1  <none>\n2  <none>\n")),
            (_has("rollout", "restart"), _result(["kubectl"], "restarted")),
            (_has("rollout", "undo"), _result(["kubectl"], "rolled back")),
            (_has("get", "pods", "-o", "json"), _result(["kubectl"], _pods_json(3, 3))),
            (
                _has("get", "deployment", "-o", "json"),
                _result(
                    ["kubectl"],
                    json.dumps(
                        {
                            "metadata": {"name": "tiny-llm-gateway", "namespace": "tiny-llm", "generation": 2},
                            "spec": {
                                "replicas": 3,
                                "template": {
                                    "spec": {"containers": [{"image": "tiny-llm:1.0.0"}]}
                                },
                            },
                            "status": {
                                "readyReplicas": 3,
                                "availableReplicas": 3,
                                "updatedReplicas": 3,
                                "observedGeneration": 2,
                            },
                        }
                    ),
                ),
            ),
            (
                _has("get", "service", "-o", "json"),
                _result(
                    ["kubectl"],
                    json.dumps(
                        {
                            "metadata": {"name": "tiny-llm-gateway", "namespace": "tiny-llm"},
                            "spec": {
                                "type": "ClusterIP",
                                "clusterIP": "10.96.162.232",
                                "ports": [{"port": 80, "targetPort": "http"}],
                                "selector": {"app": "tiny-llm-gateway"},
                            },
                        }
                    ),
                ),
            ),
            (_has("get", "hpa", "-o", "json"), _result(["kubectl"], _hpa_json())),
            (_has("get", "hpa"), _result(["kubectl"], "tiny-llm-gateway  unknown")),
            (_has("get", "apiservice"), _result(["kubectl"], "NotFound", rc=1)),
            (_has("top", "pods"), _result(["kubectl"], "Metrics API not available", rc=1)),
            (
                _has("apply", "--dry-run=client"),
                _result(["kubectl"], "no matches for kind ScaledObject", rc=1),
            ),
            (_has("get", "crd"), _result(["kubectl"], "NotFound", rc=1)),
        ]
    )


def test_run_deployment_end_to_end_with_mocks(tmp_path):
    repo = _make_repo(tmp_path)
    runner = _deployment_runner()
    pf = _FakePortForward()

    def fake_get(url, timeout=10.0):
        return {
            "ok": True,
            "status": 200,
            "body": {"status": "ok", "max_batch_size": 8, "block_size": 128},
            "latency_ms": 2.0,
            "error": None,
        }

    def fake_post(url, payload, timeout=60.0):
        return {
            "ok": True,
            "status": 200,
            "body": {
                "text": "hello",
                "prompt_tokens": 4,
                "completion_tokens": 16,
                "finish_reason": "length",
            },
            "latency_ms": 25.0,
            "error": None,
        }

    results = run_deployment(
        repo_root=repo,
        skip_build=True,
        requests=20,
        concurrency=4,
        results_path="reports/results.json",
        logs_path="reports/logs.txt",
        runner=runner,
        http_get=fake_get,
        http_post=fake_post,
        port_forward_factory=lambda ns, svc, port: pf,
    )
    assert results["verdict"].startswith("Deployed tiny-llm:1.0.0")
    assert results["summary"]["deployment_ok"] is True
    assert results["summary"]["pods_ready"] == 3
    assert results["summary"]["health_ok"] is True
    assert results["summary"]["generate_ok"] is True
    assert results["summary"]["load_test_ok"] == 20
    assert results["summary"]["load_test_p50_ms"] == 25.0
    assert results["summary"]["rollout_ok"] is True
    assert results["summary"]["rollback_ok"] is True
    assert results["summary"]["hpa_applied"] is True
    assert results["summary"]["metrics_server_available"] is False
    assert results["summary"]["keda_crd_installed"] is False
    assert results["summary"]["cloud_available"] is False
    assert results["cloud"]["available"] is False
    assert results["caveats"]
    assert pf.entered and pf.exited
    results_file = repo / "reports" / "results.json"
    assert results_file.is_file()
    saved = json.loads(results_file.read_text(encoding="utf-8"))
    assert saved["verdict"] == results["verdict"]
    for key in (
        "verdict",
        "cluster",
        "image",
        "pods",
        "health",
        "generate",
        "load_test",
        "rollout",
        "rollback",
        "hpa",
        "keda",
        "caveats",
    ):
        assert key in saved
    assert (repo / "reports" / "logs.txt").is_file()


def test_run_deployment_port_forward_failure(tmp_path):
    repo = _make_repo(tmp_path)
    runner = _deployment_runner()
    pf = _FakePortForward(error="port-forward failed")

    results = run_deployment(
        repo_root=repo,
        skip_build=True,
        skip_rollout=True,
        requests=5,
        results_path="reports/results.json",
        logs_path="reports/logs.txt",
        runner=runner,
        port_forward_factory=lambda ns, svc, port: pf,
    )
    assert results["summary"]["deployment_ok"] is False
    assert results["verdict"].startswith("Deployment incomplete")
    assert results["health"]["ok"] is False
    assert results["generate"]["ok"] is False
    assert results["load_test"]["ok_count"] == 0
    assert "port-forward failed" in results["port_forward_error"]
    assert (repo / "reports" / "results.json").is_file()


def test_build_parser_defaults():
    args = build_parser().parse_args([])
    assert args.namespace == "tiny-llm"
    assert args.deployment == "tiny-llm-gateway"
    assert args.service == "tiny-llm-gateway"
    assert args.image == "tiny-llm:1.0.0"
    assert args.requests == 20
    assert args.concurrency == 4
    assert args.max_new_tokens == 16
    assert args.skip_build is False
    assert args.skip_rollout is False
