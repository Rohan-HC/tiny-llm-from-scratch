"""Tests for Phase 9 deployment extras: load test, cold start, failover, manifests."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import torch
import yaml

from tiny_llm import deployment as deployment_module
from tiny_llm.config import ModelConfig
from tiny_llm.deployment import (
    DEFAULT_CHECKPOINT,
    DEFAULT_DEPLOY_DIR,
    DEFAULT_TOKENIZER,
    EndpointError,
    FailoverRouter,
    MockEndpoint,
    MockStreamGenerator,
    _cold_start_subprocess_script,
    _summarize_cold_runs,
    _validate_manifest,
    build_parser,
    check_docker,
    generate_deploy_manifests,
    latency_stats,
    main,
    measure_cold_start,
    percentile,
    run_deployment_benchmark,
    run_failover_simulation,
    run_load_test,
)
from tiny_llm.model import GPT
from tiny_llm.tokenizer import BPETokenizer


def _build_tiny_assets(tmp_path):
    text = (
        "Once upon a time there was a little cat. The cat liked to play in the park. "
        "A dog named Max ran after a ball. They were happy friends. "
    ) * 10
    tokenizer = BPETokenizer.train(text, vocab_size=300)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=64,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )
    torch.manual_seed(0)
    model = GPT(cfg).eval()
    checkpoint = tmp_path / "best.pt"
    torch.save(
        {"model": model.state_dict(), "model_config": cfg.__dict__},
        checkpoint,
    )
    return checkpoint, tokenizer_path


# --- stats helpers ---------------------------------------------------------


def test_percentile_linear_interpolation():
    assert percentile([], 0.5) == 0.0
    assert percentile([7.0], 0.99) == 7.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == pytest.approx(2.5)
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.95) == pytest.approx(3.85)


def test_latency_stats_empty_and_values():
    assert latency_stats([]) == {
        "count": 0,
        "mean": 0.0,
        "p50": 0.0,
        "p95": 0.0,
        "p99": 0.0,
        "min": 0.0,
        "max": 0.0,
    }
    stats = latency_stats([1.0, 2.0, 3.0, 4.0, 5.0])
    assert stats["count"] == 5
    assert stats["mean"] == 3.0
    assert stats["p50"] == 3.0
    assert stats["p95"] == pytest.approx(4.8)
    assert stats["p99"] == pytest.approx(4.96)
    assert stats["min"] == 1.0
    assert stats["max"] == 5.0


# --- load test -------------------------------------------------------------


def test_mock_stream_generator_counts():
    generator = MockStreamGenerator(
        answer="hi", prompt_tokens=3, completion_tokens=10, delay_s=0.0
    )
    result = generator.generate("prompt", max_new_tokens=4)
    assert result.text == "hi"
    assert result.prompt_tokens == 3
    assert result.completion_tokens == 4
    assert generator.calls == 1
    assert generator.successes == 1
    assert generator.failures == 0


def test_run_load_test_single_worker_deterministic():
    results = run_load_test(
        num_streams=40,
        workers=1,
        users=4,
        unique_queries=10,
        delay_s=0.0,
        seed=7,
    )
    assert results["streams"] == 40
    assert results["completed"] == 40
    assert results["wall_s"] >= 0.0
    assert results["throughput_streams_per_s"] > 0
    assert results["cache"]["hits"] == 30
    assert results["cache"]["misses"] == 10
    assert results["cache"]["hit_rate"] == pytest.approx(0.75)
    assert results["routes"] == {"cache": 30, "tiny_model": 10}
    assert results["statuses"] == {
        "ok": 10,
        "cache": 30,
        "rate_limited": 0,
        "budget_exceeded": 0,
        "error": 0,
    }
    assert results["errors"] == 0
    assert results["generator"]["calls"] == 10
    assert results["generator"]["successes"] == 10
    stats = results["latency_ms"]
    assert stats["count"] == 40
    assert stats["p50"] <= stats["p95"] <= stats["p99"]
    assert set(results["latency_ms_by_route"]) == {"cache", "tiny_model"}
    assert results["metrics"]["requests_total"] == 40


def test_run_load_test_threaded():
    results = run_load_test(
        num_streams=60,
        workers=8,
        users=6,
        unique_queries=12,
        delay_s=0.0,
        seed=7,
    )
    assert results["completed"] == 60
    assert results["throughput_streams_per_s"] > 0
    assert results["cache"]["hits"] + results["cache"]["misses"] == 60
    assert results["cache"]["hits"] >= 30
    assert sum(results["statuses"].values()) == 60
    assert sum(results["routes"].values()) == 60
    assert results["latency_ms"]["p99"] >= results["latency_ms"]["p95"]


def test_run_load_test_zero_streams():
    results = run_load_test(num_streams=0, workers=2, users=1)
    assert results["completed"] == 0
    assert results["throughput_streams_per_s"] == 0.0
    assert results["latency_ms"]["count"] == 0


def test_run_load_test_rejects_invalid_args():
    with pytest.raises(ValueError):
        run_load_test(num_streams=-1)
    with pytest.raises(ValueError):
        run_load_test(workers=0)
    with pytest.raises(ValueError):
        run_load_test(users=0)
    with pytest.raises(ValueError):
        run_load_test(unique_queries=0)


# --- cold start ------------------------------------------------------------


def test_summarize_cold_runs():
    runs = [
        {
            "tokenizer_load_ms": 1.0,
            "model_load_ms": 10.0,
            "first_token_ms": 5.0,
            "total_ms": 16.0,
            "wall_ms": 100.0,
        },
        {
            "tokenizer_load_ms": 3.0,
            "model_load_ms": 20.0,
            "first_token_ms": 7.0,
            "total_ms": 30.0,
            "wall_ms": 200.0,
        },
    ]
    summary = _summarize_cold_runs(runs)
    assert summary["tokenizer_load_ms"] == {
        "median": 2.0,
        "min": 1.0,
        "max": 3.0,
    }
    assert summary["model_load_ms"]["median"] == 15.0
    assert summary["total_ms"]["max"] == 30.0
    assert summary["wall_ms"]["median"] == 150.0
    assert _summarize_cold_runs([]) == {}


def test_cold_start_subprocess_script_compiles():
    script = _cold_start_subprocess_script(
        "checkpoints/best.pt",
        "data/tokenizer.json",
        "Once upon a time",
        "cpu",
    )
    compile(script, "cold_start.py", "exec")
    assert "BPETokenizer.load" in script
    assert "load_model" in script


def test_measure_cold_start_missing_checkpoint(tmp_path):
    result = measure_cold_start(
        checkpoint=str(tmp_path / "missing.pt"),
        tokenizer_path=str(tmp_path / "missing.json"),
    )
    assert result["blocked"] is True
    assert "checkpoint not found" in result["blocker"]


def test_measure_cold_start_missing_tokenizer(tmp_path):
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"x")
    result = measure_cold_start(
        checkpoint=str(checkpoint),
        tokenizer_path=str(tmp_path / "missing.json"),
    )
    assert result["blocked"] is True
    assert "tokenizer not found" in result["blocker"]


def test_measure_cold_start_tiny_model(tmp_path):
    checkpoint, tokenizer_path = _build_tiny_assets(tmp_path)
    result = measure_cold_start(
        checkpoint=str(checkpoint),
        tokenizer_path=str(tokenizer_path),
        device="cpu",
        runs=1,
        subprocess_runs=0,
    )
    assert result["blocked"] is False
    assert len(result["in_process"]["runs"]) == 1
    run = result["in_process"]["runs"][0]
    assert run["tokenizer_load_ms"] >= 0.0
    assert run["model_load_ms"] >= 0.0
    assert run["first_token_ms"] >= 0.0
    assert run["total_ms"] >= run["model_load_ms"]
    assert result["summary"]["total_cold_start_ms"] == run["total_ms"]
    assert result["summary"]["subprocess_wall_ms"] is None


def test_measure_cold_start_tiny_subprocess(tmp_path):
    checkpoint, tokenizer_path = _build_tiny_assets(tmp_path)
    result = measure_cold_start(
        checkpoint=str(checkpoint),
        tokenizer_path=str(tokenizer_path),
        device="cpu",
        runs=0,
        subprocess_runs=1,
    )
    assert result["blocked"] is False
    assert result["in_process"]["runs"] == []
    assert len(result["subprocess"]["runs"]) == 1
    run = result["subprocess"]["runs"][0]
    assert run["wall_ms"] > 0
    assert run["total_ms"] > 0
    assert run["tokenizer_load_ms"] >= 0.0
    assert result["summary"]["subprocess_wall_ms"] == run["wall_ms"]


# --- failover --------------------------------------------------------------


def test_mock_endpoint_failure_injection():
    endpoint = MockEndpoint(
        name="spot-a",
        region="region-a",
        latency_ms=0.0,
        fail_from_request=2,
        fail_until_request=3,
    )
    assert endpoint.call("p", 0) == "spot-a: p"
    assert endpoint.call("p", 1) == "spot-a: p"
    with pytest.raises(EndpointError):
        endpoint.call("p", 2)
    with pytest.raises(EndpointError):
        endpoint.call("p", 3)
    assert endpoint.call("p", 4) == "spot-a: p"
    assert endpoint.calls == 5
    assert endpoint.successes == 3
    assert endpoint.failures == 2


def test_mock_endpoint_fail_on_requests():
    endpoint = MockEndpoint(
        name="e", region="r", latency_ms=0.0, fail_on_requests={1}
    )
    assert endpoint.call("p", 0) == "e: p"
    with pytest.raises(EndpointError):
        endpoint.call("p", 1)
    assert endpoint.should_fail(1) is True
    assert endpoint.should_fail(2) is False


def test_failover_router_uses_next_endpoint():
    primary = MockEndpoint(
        name="primary",
        region="a",
        latency_ms=0.0,
        fail_from_request=1,
    )
    secondary = MockEndpoint(
        name="secondary", region="b", latency_ms=0.0
    )
    router = FailoverRouter([primary, secondary])
    first = router.handle("p", 0)
    assert first["ok"] is True
    assert first["endpoint"] == "primary"
    assert first["attempts"] == 1
    assert first["failover"] is False
    second = router.handle("p", 1)
    assert second["ok"] is True
    assert second["endpoint"] == "secondary"
    assert second["attempts"] == 2
    assert second["failover"] is True
    assert len(second["errors"]) == 1
    assert router.attempts_total == 3
    assert router.endpoint_usage == {"primary": 1, "secondary": 1}
    assert router.endpoint_failures == {"primary": 1, "secondary": 0}


def test_failover_router_all_endpoints_fail():
    endpoints = [
        MockEndpoint(
            name="a", region="a", latency_ms=0.0, fail_from_request=0
        ),
        MockEndpoint(
            name="b", region="b", latency_ms=0.0, fail_from_request=0
        ),
    ]
    router = FailoverRouter(endpoints)
    result = router.handle("p", 0)
    assert result["ok"] is False
    assert result["endpoint"] is None
    assert result["attempts"] == 2
    assert len(result["errors"]) == 2
    assert result["answer"] is None


def test_run_failover_simulation_scenarios():
    results = run_failover_simulation(
        requests=20, seed=7, latency_scale=0.1
    )
    assert set(results["scenarios"]) == {
        "baseline",
        "spot_interruption",
        "region_outage",
    }
    baseline = results["scenarios"]["baseline"]
    assert baseline["success_rate"] == 1.0
    assert baseline["failover_requests"] == 0
    assert baseline["failover_success_rate"] == 1.0
    assert baseline["endpoint_usage"]["spot-a"] == 20
    spot = results["scenarios"]["spot_interruption"]
    assert spot["success_rate"] == 1.0
    assert spot["failover_requests"] == 12
    assert spot["failover_success_rate"] == 1.0
    assert spot["endpoint_usage"]["spot-a"] == 8
    assert spot["endpoint_usage"]["ondemand-a"] == 12
    assert spot["endpoint_failures"]["spot-a"] == 12
    region = results["scenarios"]["region_outage"]
    assert region["success_rate"] == 1.0
    assert region["failover_requests"] == 7
    assert region["failover_success_rate"] == 1.0
    assert region["endpoint_usage"]["spot-b"] > 0
    assert region["endpoint_usage"]["ondemand-b"] > 0
    assert region["endpoint_failures"]["spot-a"] == 7
    assert region["endpoint_failures"]["ondemand-a"] == 7
    for scenario in results["scenarios"].values():
        stats = scenario["latency_ms"]
        assert stats["p50"] <= stats["p95"] <= stats["p99"]
        assert scenario["attempts_total"] >= scenario["requests"]
    summary = results["summary"]
    assert summary["requests"] == 60
    assert summary["success_rate"] == 1.0
    assert summary["failover_requests"] == 19
    assert summary["failover_success_rate"] == 1.0
    assert summary["baseline_p50_ms"] <= summary["region_outage_p95_ms"]


def test_run_failover_simulation_zero_requests():
    results = run_failover_simulation(requests=0, latency_scale=0.0)
    for scenario in results["scenarios"].values():
        assert scenario["requests"] == 0
        assert scenario["success_rate"] == 0.0
        assert scenario["failover_requests"] == 0
        assert scenario["failover_success_rate"] == 1.0
    assert results["summary"]["success_rate"] == 0.0


def test_run_failover_simulation_rejects_negative():
    with pytest.raises(ValueError):
        run_failover_simulation(requests=-1)


# --- manifests -------------------------------------------------------------


def test_generate_deploy_manifests(tmp_path):
    deploy_dir = tmp_path / "deploy"
    result = generate_deploy_manifests(
        deploy_dir=deploy_dir,
        docker_check={"available": False, "error": "daemon not running"},
    )
    assert result["applied"] is False
    assert "Docker daemon is not running" in result["apply_blocker"]
    assert result["docker"] == {
        "available": False,
        "error": "daemon not running",
    }
    assert result["validated"] is True
    assert result["count"] == 8
    paths = {item["path"] for item in result["files"]}
    assert paths == {
        "k8s/deployment.yaml",
        "k8s/service.yaml",
        "k8s/hpa.yaml",
        "k8s/keda-scaledobject.yaml",
        "prometheus/prometheus.yml",
        "grafana/dashboard.json",
        "otel/collector.yaml",
        "README.md",
    }
    for item in result["files"]:
        assert item["valid"] is True
        assert item["error"] is None
        assert (deploy_dir / item["path"]).exists()
        assert item["bytes"] > 0
    deployment = yaml.safe_load(
        (deploy_dir / "k8s/deployment.yaml").read_text(encoding="utf-8")
    )
    assert deployment["kind"] == "Deployment"
    assert deployment["metadata"]["name"] == "tiny-llm-gateway"
    assert deployment["spec"]["replicas"] == 3
    container = deployment["spec"]["template"]["spec"]["containers"][0]
    assert container["image"] == "tiny-llm:1.0.0"
    assert container["readinessProbe"]["httpGet"]["path"] == "/healthz"
    assert container["livenessProbe"]["httpGet"]["path"] == "/healthz"
    assert container["resources"]["limits"]["memory"] == "1Gi"
    assert container["securityContext"]["runAsNonRoot"] is True
    service = yaml.safe_load(
        (deploy_dir / "k8s/service.yaml").read_text(encoding="utf-8")
    )
    assert service["kind"] == "Service"
    assert service["spec"]["ports"][0]["port"] == 80
    assert service["spec"]["ports"][0]["targetPort"] == "http"
    hpa = yaml.safe_load(
        (deploy_dir / "k8s/hpa.yaml").read_text(encoding="utf-8")
    )
    assert hpa["kind"] == "HorizontalPodAutoscaler"
    assert hpa["spec"]["minReplicas"] == 2
    assert hpa["spec"]["maxReplicas"] == 10
    assert len(hpa["spec"]["metrics"]) == 2
    keda = yaml.safe_load(
        (deploy_dir / "k8s/keda-scaledobject.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert keda["kind"] == "ScaledObject"
    assert keda["spec"]["minReplicaCount"] == 2
    assert keda["spec"]["maxReplicaCount"] == 20
    assert len(keda["spec"]["triggers"]) == 2
    prometheus = yaml.safe_load(
        (deploy_dir / "prometheus/prometheus.yml").read_text(
            encoding="utf-8"
        )
    )
    assert prometheus["scrape_configs"][0]["job_name"] == (
        "tiny-llm-gateway"
    )
    otel = yaml.safe_load(
        (deploy_dir / "otel/collector.yaml").read_text(encoding="utf-8")
    )
    assert "otlp" in otel["receivers"]
    assert "traces" in otel["service"]["pipelines"]
    assert "metrics" in otel["service"]["pipelines"]
    dashboard = json.loads(
        (deploy_dir / "grafana/dashboard.json").read_text(
            encoding="utf-8"
        )
    )
    assert dashboard["uid"] == "tiny-llm-gateway"
    assert len(dashboard["panels"]) == 9
    assert dashboard["templating"]["list"][0]["name"] == "DS_PROMETHEUS"
    readme = (deploy_dir / "README.md").read_text(encoding="utf-8")
    assert "not applied" in readme.lower()
    assert "Docker daemon" in readme
    assert "kubectl apply" in readme


def test_generate_deploy_manifests_with_docker_available(tmp_path):
    result = generate_deploy_manifests(
        deploy_dir=tmp_path / "deploy",
        docker_check={"available": True, "server_version": "27.0"},
    )
    assert result["applied"] is False
    assert "does not apply" in result["apply_blocker"]
    assert result["validated"] is True


def test_validate_manifest_invalid_cases():
    assert _validate_manifest("k8s/deployment.yaml", "")["valid"] is False
    assert (
        _validate_manifest(
            "k8s/deployment.yaml",
            "apiVersion: apps/v1\nkind: Deployment\nmetadata:\n  name: x\nspec: {}\n",
        )["valid"]
        is False
    )
    assert (
        _validate_manifest(
            "k8s/service.yaml",
            "apiVersion: v1\nkind: Service\nmetadata:\n  name: x\nspec: {}\n",
        )["valid"]
        is False
    )
    assert (
        _validate_manifest(
            "k8s/hpa.yaml",
            "apiVersion: autoscaling/v2\nkind: HorizontalPodAutoscaler\nmetadata:\n  name: x\nspec: {}\n",
        )["valid"]
        is False
    )
    assert (
        _validate_manifest(
            "k8s/keda-scaledobject.yaml",
            "apiVersion: keda.sh/v1alpha1\nkind: ScaledObject\nmetadata:\n  name: x\nspec: {}\n",
        )["valid"]
        is False
    )
    assert (
        _validate_manifest(
            "prometheus/prometheus.yml", "global: {}\n"
        )["valid"]
        is False
    )
    assert (
        _validate_manifest(
            "otel/collector.yaml", "receivers: {}\n"
        )["valid"]
        is False
    )
    assert (
        _validate_manifest(
            "grafana/dashboard.json", '{"title": "x"}'
        )["valid"]
        is False
    )
    assert (
        _validate_manifest("grafana/dashboard.json", "{bad")["valid"]
        is False
    )


def test_check_docker_available(monkeypatch):
    monkeypatch.setattr(
        deployment_module.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(
            args=["docker"], returncode=0, stdout="27.1\n", stderr=""
        ),
    )
    info = check_docker()
    assert info["available"] is True
    assert info["server_version"] == "27.1"
    assert info["error"] is None


def test_check_docker_unavailable(monkeypatch):
    monkeypatch.setattr(
        deployment_module.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(
            args=["docker"],
            returncode=1,
            stdout="",
            stderr="daemon not running",
        ),
    )
    info = check_docker()
    assert info["available"] is False
    assert "daemon not running" in info["error"]


def test_check_docker_missing_binary(monkeypatch):
    def boom(*args, **kwargs):
        raise FileNotFoundError("docker not found")

    monkeypatch.setattr(deployment_module.subprocess, "run", boom)
    info = check_docker()
    assert info["available"] is False
    assert "FileNotFoundError" in info["error"]


# --- benchmark -------------------------------------------------------------


def _run_small_benchmark(tmp_path, **overrides):
    kwargs = {
        "results_path": str(tmp_path / "deployment.json"),
        "streams": 20,
        "workers": 4,
        "users": 4,
        "unique_queries": 5,
        "stream_delay_s": 0.0,
        "failover_requests": 10,
        "cold_start_runs": 0,
        "cold_start_subprocess_runs": 0,
        "deploy_dir": str(tmp_path / "deploy"),
        "seed": 7,
        "docker_check": {"available": False, "error": "no docker"},
    }
    kwargs.update(overrides)
    return run_deployment_benchmark(**kwargs)


def test_run_deployment_benchmark_schema(tmp_path):
    results = _run_small_benchmark(tmp_path)
    results_path = tmp_path / "deployment.json"
    assert results_path.exists()
    assert json.loads(results_path.read_text(encoding="utf-8")) == results
    assert set(results) == {
        "verdict",
        "summary",
        "config",
        "load_test",
        "cold_start",
        "failover",
        "manifests",
        "caveats",
    }
    summary = results["summary"]
    assert summary["load_test_streams"] == 20
    assert summary["load_test_throughput_streams_per_s"] > 0
    assert summary["load_test_p50_ms"] <= summary["load_test_p95_ms"]
    assert summary["load_test_p95_ms"] <= summary["load_test_p99_ms"]
    assert summary["cold_start_total_ms"] is None
    assert summary["cold_start_blocked"] is False
    assert summary["failover_success_rate"] == 1.0
    assert summary["failover_failover_success_rate"] == 1.0
    assert summary["failover_requests"] > 0
    assert summary["manifests_generated"] == 8
    assert summary["manifests_validated"] is True
    assert summary["manifests_applied"] is False
    assert results["cold_start"]["skipped"] is True
    assert results["load_test"]["completed"] == 20
    assert results["manifests"]["applied"] is False
    assert results["verdict"].startswith("20-stream load test")
    assert "cold start skipped" in results["verdict"]
    assert "manifests validated, not applied" in results["verdict"]
    assert (tmp_path / "deploy" / "k8s" / "deployment.yaml").exists()


def test_run_deployment_benchmark_skips(tmp_path):
    results = _run_small_benchmark(
        tmp_path,
        run_cold_start=False,
        run_manifests=False,
    )
    assert results["cold_start"]["skipped"] is True
    assert results["manifests"]["skipped"] is True
    assert results["summary"]["manifests_generated"] == 0
    assert results["summary"]["manifests_validated"] is False
    assert not (tmp_path / "deploy").exists()


def test_run_deployment_benchmark_cold_start_blocked(tmp_path):
    results = _run_small_benchmark(
        tmp_path,
        cold_start_runs=1,
        cold_start_subprocess_runs=0,
        checkpoint=str(tmp_path / "missing.pt"),
        tokenizer_path=str(tmp_path / "missing.json"),
    )
    assert results["cold_start"]["blocked"] is True
    assert results["summary"]["cold_start_blocked"] is True
    assert results["summary"]["cold_start_total_ms"] is None
    assert "cold start blocked" in results["verdict"]


def test_run_deployment_benchmark_without_results_path(tmp_path):
    results = _run_small_benchmark(tmp_path, results_path="")
    assert results["summary"]["load_test_streams"] == 20


# --- CLI -------------------------------------------------------------------


def test_build_parser_defaults():
    args = build_parser().parse_args([])
    assert args.results == "reports/phase9_deployment_results.json"
    assert args.streams == 1000
    assert args.workers == 32
    assert args.users == 50
    assert args.unique_queries == 200
    assert args.stream_delay_ms == 2.0
    assert args.failover_requests == 100
    assert args.cold_start_runs == 3
    assert args.cold_start_subprocess_runs == 2
    assert args.checkpoint == DEFAULT_CHECKPOINT
    assert args.tokenizer == DEFAULT_TOKENIZER
    assert args.device == "auto"
    assert args.deploy_dir == DEFAULT_DEPLOY_DIR
    assert args.seed == 1337
    assert args.skip_cold_start is False
    assert args.skip_manifests is False


def test_build_parser_custom_args():
    args = build_parser().parse_args(
        [
            "--results",
            "out.json",
            "--streams",
            "50",
            "--workers",
            "8",
            "--users",
            "5",
            "--unique-queries",
            "10",
            "--stream-delay-ms",
            "0.5",
            "--failover-requests",
            "20",
            "--cold-start-runs",
            "1",
            "--cold-start-subprocess-runs",
            "0",
            "--checkpoint",
            "c.pt",
            "--tokenizer",
            "t.json",
            "--device",
            "cpu",
            "--deploy-dir",
            "d",
            "--seed",
            "9",
            "--skip-cold-start",
            "--skip-manifests",
        ]
    )
    assert args.results == "out.json"
    assert args.streams == 50
    assert args.workers == 8
    assert args.users == 5
    assert args.unique_queries == 10
    assert args.stream_delay_ms == 0.5
    assert args.failover_requests == 20
    assert args.cold_start_runs == 1
    assert args.cold_start_subprocess_runs == 0
    assert args.checkpoint == "c.pt"
    assert args.tokenizer == "t.json"
    assert args.device == "cpu"
    assert args.deploy_dir == "d"
    assert args.seed == 9
    assert args.skip_cold_start is True
    assert args.skip_manifests is True


def test_main_writes_results_and_prints_summary(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(
        deployment_module,
        "check_docker",
        lambda **kwargs: {
            "available": False,
            "server_version": None,
            "error": "no docker",
        },
    )
    results_path = tmp_path / "deployment.json"
    deploy_dir = tmp_path / "deploy"
    code = main(
        [
            "--streams",
            "20",
            "--workers",
            "4",
            "--users",
            "4",
            "--unique-queries",
            "5",
            "--stream-delay-ms",
            "0",
            "--failover-requests",
            "10",
            "--skip-cold-start",
            "--deploy-dir",
            str(deploy_dir),
            "--results",
            str(results_path),
        ]
    )
    assert code == 0
    output = capsys.readouterr().out
    assert str(results_path) in output
    assert "streams=20" in output
    assert "manifests=8" in output
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["summary"]["load_test_streams"] == 20
    assert payload["summary"]["manifests_validated"] is True
    assert (deploy_dir / "README.md").exists()


def test_main_invalid_streams_exits(tmp_path):
    with pytest.raises(SystemExit):
        main(
            [
                "--streams",
                "-1",
                "--skip-cold-start",
                "--skip-manifests",
                "--results",
                str(tmp_path / "x.json"),
            ]
        )
