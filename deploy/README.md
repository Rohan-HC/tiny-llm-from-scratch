# Deployment manifests and Phase 11 real Kubernetes deployment

These manifests were **applied and verified on a real local Kubernetes cluster**
(Docker Desktop, context `docker-desktop`, namespace `tiny-llm`) in Phase 11.
Cloud deployment (EKS/GKE/AKS) is **blocked**: there are no cloud credentials or
spend budget on this machine, so the real deployment target is the local
Docker Desktop cluster.

## Files

| File | Kind | Status |
|---|---|---|
| `Dockerfile` | Image build | Built `tiny-llm:1.0.0` (1,392,441,892 bytes / 1327.94 MiB, 136 s) |
| `k8s/namespace.yaml` | Namespace | Applied (`tiny-llm`, restricted Pod Security labels) |
| `k8s/deployment.yaml` | Deployment | Applied, 3/3 pods Ready |
| `k8s/service.yaml` | Service | Applied, ClusterIP port 80 -> `http` (8000) |
| `k8s/hpa.yaml` | HorizontalPodAutoscaler | Applied, but metrics-server is absent so targets are unknown |
| `k8s/keda-scaledobject.yaml` | ScaledObject | Client-side dry-run only; KEDA CRD is not installed |
| `prometheus/prometheus.yml` | PrometheusConfig | Not applied (no Prometheus in the cluster) |
| `grafana/dashboard.json` | GrafanaDashboard | Not imported (no Grafana in the cluster) |
| `otel/collector.yaml` | OpenTelemetryCollector | Not applied (no collector/operator in the cluster) |

## What is deployed

- **Image** (`deploy/Dockerfile`): `python:3.12-slim` + CPU-only `torch==2.9.1+cpu`
  + `numpy`, the `tiny_llm` package, `checkpoints/phase2/clean/best.pt`,
  `data/phase2/tokenizer.json`, and `data/phase7/corpus`. Runs as non-root uid/gid
  1000, writes only to `/tmp` (emptyDir), and is compatible with
  `readOnlyRootFilesystem: true`. Entrypoint:
  `python -m tiny_llm.server --host 0.0.0.0 --port 8000 --checkpoint /app/checkpoints/phase2/clean/best.pt --tokenizer /app/data/phase2/tokenizer.json`.
- **Deployment** (`k8s/deployment.yaml`): 3 replicas, `maxSurge: 1`,
  `maxUnavailable: 0`, readiness/liveness probes on `GET /health` (5 s timeout,
  failureThreshold 6), requests 250m CPU / 512Mi memory, limits 1 CPU / 1Gi,
  `runAsNonRoot`, `readOnlyRootFilesystem`, dropped capabilities, `seccompProfile:
  RuntimeDefault`, and `OMP_NUM_THREADS=1` / `MKL_NUM_THREADS=1` (the container
  CPU limit is 1 core; torch thread oversubscription made generation ~10x slower).
- **Service** (`k8s/service.yaml`): ClusterIP `tiny-llm-gateway`, port 80 ->
  targetPort `http` (8000).
- **HPA** (`k8s/hpa.yaml`): 2-10 replicas on CPU 70% / memory 80%. Applied, but
  the cluster has no `metrics-server` (`v1beta1.metrics.k8s.io` not found,
  `kubectl top pods` returns `error: Metrics API not available`), so the HPA
  reports unknown metrics and does not scale.
- **KEDA** (`k8s/keda-scaledobject.yaml`): `kubectl apply --dry-run=client`
  fails with `no matches for kind "ScaledObject" in version "keda.sh/v1alpha1"`
  because the KEDA CRD is not installed. The manifest is validated structurally
  only and is not applied.

## Verification results (Phase 11)

Full evidence is in `reports/phase11_k8s_results.json` and
`reports/phase11_k8s_logs.txt`.

- Cluster: `docker-desktop`, node `desktop-control-plane` Ready, Kubernetes
  v1.34.3, containerd 2.2.0.
- Pods: 3/3 Ready (`tiny-llm-gateway-7c7cd56975-*`), 0 restarts at capture time.
- `GET /health`: HTTP 200, `{"status": "ok", "max_batch_size": 8, "block_size": 128}`
  (848.7 ms under host CPU load).
- `POST /generate` (`prompt="Once upon a time"`, `max_new_tokens=16`,
  `temperature=0.0`): HTTP 200, 16 completion tokens, 5816.9 ms for the first
  request after rollout under host load; output:
  `", there was a little girl named Lily. She loved to play with her toys"`.
- Load test (20 requests, concurrency 4, `max_new_tokens=16`, `temperature=0.0`):
  20/20 HTTP 200, p50 280.5 ms, p95 357.5 ms, p99 369.6 ms, mean 289.7 ms,
  wall 1.705 s, 11.73 req/s.
- Rolling update (`kubectl rollout restart`): succeeded in 45.4 s, revision
  15 -> 16, 3/3 active pods Ready (2 terminating pods excluded).
- Rollback (`kubectl rollout undo`): succeeded in 40.4 s, revision 16 -> 17,
  3/3 active pods Ready.
- HPA: applied, metrics-server unavailable, no scaling.
- KEDA: CRD unavailable, client-side dry-run fails as expected, not applied.

## Access the running deployment

The deployment was **left running** in namespace `tiny-llm`.

```bash
kubectl -n tiny-llm get pods,svc,hpa -o wide
kubectl -n tiny-llm port-forward svc/tiny-llm-gateway 18000:80
# in another shell:
curl http://127.0.0.1:18000/health
curl -X POST http://127.0.0.1:18000/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Once upon a time","max_new_tokens":16,"temperature":0.0}'
kubectl -n tiny-llm logs -l app=tiny-llm-gateway --tail=50
```

## Delete the deployment

```bash
kubectl delete -f deploy/k8s/hpa.yaml -f deploy/k8s/service.yaml -f deploy/k8s/deployment.yaml
kubectl delete -f deploy/k8s/namespace.yaml
docker rmi tiny-llm:1.0.0   # optional: remove the local image
```

## Rebuild and redeploy

The automated workflow builds the image from a minimal staged context, applies
the manifests, waits for rollout, port-forwards the Service, checks `/health`
and `/generate`, runs the load test, exercises `kubectl rollout restart` and
`kubectl rollout undo`, checks HPA/KEDA, captures logs, and writes the results
JSON:

```bash
PYTHONPATH=src python -m tiny_llm.k8s_deploy
```

Manual equivalent:

```bash
# Stage only the files needed by deploy/Dockerfile (avoids sending the whole repo)
mkdir -p /tmp/tiny-llm-ctx/src /tmp/tiny-llm-ctx/checkpoints/phase2/clean \
         /tmp/tiny-llm-ctx/data/phase2 /tmp/tiny-llm-ctx/data/phase7
cp -r src/tiny_llm /tmp/tiny-llm-ctx/src/
cp checkpoints/phase2/clean/best.pt /tmp/tiny-llm-ctx/checkpoints/phase2/clean/
cp data/phase2/tokenizer.json /tmp/tiny-llm-ctx/data/phase2/
cp -r data/phase7/corpus /tmp/tiny-llm-ctx/data/phase7/
docker build -f deploy/Dockerfile -t tiny-llm:1.0.0 /tmp/tiny-llm-ctx
kubectl apply -f deploy/k8s/namespace.yaml
kubectl apply -f deploy/k8s/deployment.yaml
kubectl apply -f deploy/k8s/service.yaml
kubectl apply -f deploy/k8s/hpa.yaml
kubectl rollout status deployment/tiny-llm-gateway -n tiny-llm --timeout=180s
```

## Caveats

- **Cloud is blocked**: no cloud credentials or spend budget; this is a real
  local Kubernetes deployment on Docker Desktop, not a cloud deployment.
- **metrics-server is not installed**: the HPA is applied but cannot compute
  CPU/memory utilization and stays at unknown metrics.
- **KEDA CRD is not installed**: `keda-scaledobject.yaml` passes structural
  validation only; `kubectl apply --dry-run=client` fails with
  `no matches for kind "ScaledObject" in version "keda.sh/v1alpha1"`.
- **No `/metrics` endpoint**: `tiny_llm.server` exposes `/health`, `/stats`, and
  `/generate` only. Prometheus scrape annotations were removed from the
  Deployment so Prometheus does not scrape a 404; the Phase 9 Grafana dashboard
  has no live metrics source in this cluster.
- **Image size**: the CPU-only torch image is ~1.33 GiB uncompressed. The host
  C: drive was nearly full during the first pull; the first image pull filled
  the disk and required a WSL/Docker Desktop restart before the pods became
  Ready. The deployment was left running.
- **Probe timeouts**: the host was heavily loaded by other workloads; 2 s
  liveness probe timeouts caused restarts (exit code 137). Probe timeouts were
  increased to 5 s with `failureThreshold: 6`, after which pods ran with 0
  restarts.
- **Load test scope**: 20 requests through `kubectl port-forward` with
  `max_new_tokens=16`, `temperature=0.0`, concurrency 4; latencies include
  port-forward overhead and host CPU contention.
- **Rolling update scope**: `kubectl rollout restart` + `kubectl rollout undo`
  on the same image; no second image version was built.
- **No Ingress, TLS, NetworkPolicy, or PodDisruptionBudget** is included.
