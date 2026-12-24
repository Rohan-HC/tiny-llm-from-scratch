# Deployment manifests

These manifests are **generated and validated, not applied**.
Docker daemon is not running; manifests are generated and validated only (not applied).

Docker check: Docker daemon unavailable: failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine; check if the path is correct and if the daemon is running: open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified.

## Files

| File | Kind | Validation | Bytes |
|---|---|---|---|
| `k8s/deployment.yaml` | Deployment | valid | 2434 |
| `k8s/service.yaml` | Service | valid | 246 |
| `k8s/hpa.yaml` | HorizontalPodAutoscaler | valid | 829 |
| `k8s/keda-scaledobject.yaml` | ScaledObject | valid | 690 |
| `prometheus/prometheus.yml` | PrometheusConfig | valid | 1037 |
| `grafana/dashboard.json` | GrafanaDashboard | valid | 7340 |
| `otel/collector.yaml` | OpenTelemetryCollector | valid | 866 |

## What is here

- `k8s/deployment.yaml` — 3-replica gateway Deployment with readiness and liveness probes, resource requests/limits, a read-only root filesystem, and OTel/Prometheus environment variables.
- `k8s/service.yaml` — ClusterIP Service exposing port 80 to the gateway's `http` port (8000).
- `k8s/hpa.yaml` — HorizontalPodAutoscaler (2–10 replicas) on CPU (70%) and memory (80%) utilization.
- `k8s/keda-scaledobject.yaml` — KEDA ScaledObject (2–20 replicas) driven by Prometheus request rate and CPU utilization.
- `prometheus/prometheus.yml` — pod-discovery scrape config that keeps pods annotated with `prometheus.io/scrape: "true"`.
- `grafana/dashboard.json` — Grafana dashboard for request rate, latency p50/p95, cache hit rate, rate limits, fallbacks, tokens, cost, guardrail flags, and error rate.
- `otel/collector.yaml` — OpenTelemetry Collector with OTLP gRPC/HTTP receivers, memory limiter, batch processor, logging and Prometheus exporters, and trace/metric pipelines.

## Applying later

The image is not built and no cluster is touched here because the Docker daemon is not running. On a machine with Docker and a cluster:

```bash
docker build -t tiny-llm:1.0.0 .
kubectl apply -f deploy/k8s/deployment.yaml
kubectl apply -f deploy/k8s/service.yaml
kubectl apply -f deploy/k8s/hpa.yaml
kubectl apply -f deploy/k8s/keda-scaledobject.yaml
kubectl apply -f deploy/otel/collector.yaml
```

Install KEDA and Prometheus Operator (or apply the scrape config to an existing Prometheus) before the ScaledObject and scrape config are useful. The Grafana dashboard can be imported as JSON and uses the `DS_PROMETHEUS` datasource variable.

## Caveats

- Manifests are validated structurally (YAML/JSON parse plus required fields), not against a live Kubernetes API server.
- The Deployment assumes the model checkpoint and tokenizer are baked into the image at `/app/checkpoints/...` and `/app/data/...`; use a PVC or object-storage init container for larger models.
- No Ingress, TLS, NetworkPolicy, or PodDisruptionBudget is included.
