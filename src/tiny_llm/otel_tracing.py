"""OpenTelemetry tracing, JSONL persistence, and trace replay for Phase 9.

Wraps the Phase 8 :class:`~tiny_llm.observability.Observability` tracer with
real OpenTelemetry spans (``opentelemetry-api`` / ``opentelemetry-sdk``),
optionally exports them to the console or an OTLP endpoint, persists every
finished span to JSONL, and replays the JSONL file to re-render and verify
the recorded traces.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from opentelemetry.context import Context
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.sdk.trace.sampling import (
    ALWAYS_OFF,
    ALWAYS_ON,
    TraceIdRatioBased,
)
from opentelemetry.trace import Status, StatusCode, set_span_in_context

from .gateway import (
    Gateway,
    GatewayConfig,
    Router,
    SemanticCache,
    StubGenerator,
    TokenBucketRateLimiter,
    UserBudget,
    _build_workload,
)
from .observability import Metrics, Observability, Span, Tracer

__all__ = [
    "JSONLSpanExporter",
    "OTelConfig",
    "OTelObservability",
    "OTelTracer",
    "TracingSetup",
    "build_parser",
    "build_tracer_provider",
    "group_spans_by_trace",
    "load_spans_jsonl",
    "main",
    "render_trace",
    "replay_traces",
    "run_otel_benchmark",
    "setup_tracing",
    "span_to_record",
    "verify_spans",
]

VALID_EXPORTERS = ("none", "console", "otlp")
REQUIRED_SPAN_FIELDS = (
    "trace_id",
    "span_id",
    "name",
    "start_time_ns",
    "end_time_ns",
    "duration_ms",
    "status",
)
_RENDER_SKIP_ATTRIBUTES = {
    "tiny_llm.trace_id",
    "tiny_llm.span_id",
    "tiny_llm.status",
}


def _jsonable(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return str(value)


def _sanitize_attribute(value):
    if value is None:
        return None
    if isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        items = list(value)
        if all(isinstance(item, (bool, int, float, str)) for item in items):
            return items
        return json.dumps(_jsonable(items), sort_keys=True)
    if isinstance(value, dict):
        return json.dumps(_jsonable(value), sort_keys=True)
    return str(value)


def _sanitize_attributes(attributes: dict | None) -> dict:
    clean: dict = {}
    for key, value in (attributes or {}).items():
        converted = _sanitize_attribute(value)
        if converted is not None:
            clean[str(key)] = converted
    return clean


@dataclass
class OTelConfig:
    """Configuration for the OpenTelemetry tracing wrapper."""

    service_name: str = "tiny-llm"
    exporter: str = "none"
    otlp_endpoint: str = "http://localhost:4317"
    jsonl_path: str | None = None
    sample_ratio: float = 1.0
    batch: bool = False
    seed: int = 1337

    def __post_init__(self) -> None:
        if self.exporter not in VALID_EXPORTERS:
            raise ValueError(
                f"exporter must be one of {VALID_EXPORTERS}, "
                f"got {self.exporter!r}"
            )
        self.sample_ratio = max(0.0, min(1.0, float(self.sample_ratio)))
        self.service_name = str(self.service_name)
        self.otlp_endpoint = str(self.otlp_endpoint)
        self.jsonl_path = (
            str(self.jsonl_path) if self.jsonl_path else None
        )


def span_to_record(span) -> dict:
    """Serialize an OpenTelemetry ``ReadableSpan`` to a JSON-safe dict."""
    context = span.context
    parent = span.parent
    attributes = {
        str(key): _jsonable(value)
        for key, value in (span.attributes or {}).items()
    }
    status_code = span.status.status_code
    if status_code == StatusCode.ERROR:
        otel_status = "error"
    elif status_code == StatusCode.OK:
        otel_status = "ok"
    else:
        otel_status = "unset"
    phase8_status = attributes.get("tiny_llm.status")
    if otel_status == "error":
        status = "error"
    elif phase8_status is not None:
        status = str(phase8_status)
    elif otel_status == "ok":
        status = "ok"
    else:
        status = "unset"
    start_ns = int(span.start_time or 0)
    end_ns = int(span.end_time or start_ns)
    resource = getattr(span, "resource", None)
    service_name = None
    if resource is not None:
        service_name = resource.attributes.get("service.name")
    return {
        "trace_id": f"{context.trace_id:032x}",
        "span_id": f"{context.span_id:016x}",
        "parent_span_id": (
            f"{parent.span_id:016x}" if parent is not None else None
        ),
        "name": span.name,
        "start_time_ns": start_ns,
        "end_time_ns": end_ns,
        "duration_ms": round(max(0.0, (end_ns - start_ns) / 1e6), 6),
        "attributes": attributes,
        "status": status,
        "otel_status": otel_status,
        "service_name": service_name,
    }


class JSONLSpanExporter(SpanExporter):
    """Append finished spans to a JSONL file, one span per line."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.exported = 0

    def export(self, spans) -> SpanExportResult:
        lines = [
            json.dumps(span_to_record(span), sort_keys=True)
            for span in spans
        ]
        if not lines:
            return SpanExportResult.SUCCESS
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                for line in lines:
                    handle.write(line + "\n")
            self.exported += len(lines)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


def _make_otlp_exporter(endpoint: str):
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
        OTLPSpanExporter,
    )

    return OTLPSpanExporter(
        endpoint=endpoint,
        insecure=str(endpoint).startswith("http://"),
    )


@dataclass
class TracingSetup:
    """A configured provider plus the names of its span exporters."""

    provider: TracerProvider
    exporters: list[str]
    config: OTelConfig


def setup_tracing(
    config: OTelConfig | None = None,
    extra_exporters: list | None = None,
) -> TracingSetup:
    """Build a ``TracerProvider`` with the configured span exporters."""
    config = config if config is not None else OTelConfig()
    resource = Resource.create(
        {
            "service.name": config.service_name,
            "service.version": "1.0.0",
        }
    )
    if config.sample_ratio >= 1.0:
        sampler = ALWAYS_ON
    elif config.sample_ratio <= 0.0:
        sampler = ALWAYS_OFF
    else:
        sampler = TraceIdRatioBased(float(config.sample_ratio))
    provider = TracerProvider(resource=resource, sampler=sampler)
    exporters: list = []
    names: list[str] = []
    if config.jsonl_path:
        exporters.append(JSONLSpanExporter(config.jsonl_path))
        names.append("jsonl")
    if config.exporter == "console":
        exporters.append(ConsoleSpanExporter(out=sys.stdout))
        names.append("console")
    elif config.exporter == "otlp":
        exporters.append(_make_otlp_exporter(config.otlp_endpoint))
        names.append("otlp")
    for exporter in extra_exporters or []:
        exporters.append(exporter)
        names.append(type(exporter).__name__)
    for exporter in exporters:
        processor_cls = (
            BatchSpanProcessor if config.batch else SimpleSpanProcessor
        )
        provider.add_span_processor(processor_cls(exporter))
    return TracingSetup(provider=provider, exporters=names, config=config)


def build_tracer_provider(
    config: OTelConfig | None = None,
    extra_exporters: list | None = None,
) -> TracerProvider:
    """Return a configured ``TracerProvider`` (see :func:`setup_tracing`)."""
    return setup_tracing(config, extra_exporters=extra_exporters).provider


class OTelTracer:
    """Phase 8-compatible tracer that emits real OpenTelemetry spans.

    Implements the same ``start_trace`` / ``start_span`` / ``end_span`` /
    ``traces`` / ``get_trace`` / ``clear`` surface as
    :class:`~tiny_llm.observability.Tracer`, so it can be dropped into
    :class:`~tiny_llm.observability.Observability` and the gateway.
    """

    def __init__(
        self,
        tracer_provider: TracerProvider,
        inner: Tracer | None = None,
        service_name: str = "tiny-llm",
    ) -> None:
        self.provider = tracer_provider
        self.inner = inner if inner is not None else Tracer()
        self.service_name = str(service_name)
        self._otel_tracer = tracer_provider.get_tracer(
            "tiny_llm.otel_tracing"
        )
        self._roots: dict[str, object] = {}
        self._otel_spans: dict[str, object] = {}
        self._lock = threading.Lock()

    def start_trace(
        self, name: str, attributes: dict | None = None
    ) -> str:
        trace_id = self.inner.start_trace(name, attributes)
        with self._lock:
            self._roots.setdefault(trace_id, None)
        return trace_id

    def start_span(
        self,
        trace_id: str,
        name: str,
        attributes: dict | None = None,
    ) -> Span:
        span = self.inner.start_span(trace_id, name, attributes)
        otel_attributes = _sanitize_attributes(attributes)
        otel_attributes["tiny_llm.trace_id"] = trace_id
        otel_attributes["tiny_llm.span_id"] = span.span_id
        with self._lock:
            root = self._roots.get(trace_id)
            if root is None:
                otel_span = self._otel_tracer.start_span(
                    name,
                    context=Context(),
                    attributes=otel_attributes,
                )
                self._roots[trace_id] = otel_span
            else:
                otel_span = self._otel_tracer.start_span(
                    name,
                    context=set_span_in_context(root),
                    attributes=otel_attributes,
                )
            self._otel_spans[span.span_id] = otel_span
        return span

    def end_span(
        self,
        span: Span,
        status: str = "ok",
        attributes: dict | None = None,
    ) -> None:
        self.inner.end_span(span, status=status, attributes=attributes)
        with self._lock:
            otel_span = self._otel_spans.pop(span.span_id, None)
        if otel_span is None:
            return
        merged = dict(span.attributes)
        merged["tiny_llm.status"] = status
        for key, value in _sanitize_attributes(merged).items():
            otel_span.set_attribute(key, value)
        if status == "error":
            description = str(merged.get("error", "error"))
            otel_span.set_status(Status(StatusCode.ERROR, description))
        elif status == "ok":
            otel_span.set_status(Status(StatusCode.OK))
        else:
            otel_span.set_status(Status(StatusCode.UNSET))
        otel_span.end(end_time=time.time_ns())

    def traces(self) -> list[dict]:
        return self.inner.traces()

    def get_trace(self, trace_id: str) -> dict | None:
        return self.inner.get_trace(trace_id)

    def clear(self) -> None:
        self.inner.clear()
        with self._lock:
            self._roots.clear()
            self._otel_spans.clear()


class OTelObservability(Observability):
    """Phase 8 ``Observability`` whose tracer emits OpenTelemetry spans."""

    def __init__(
        self,
        config: OTelConfig | None = None,
        tracer_provider: TracerProvider | None = None,
        inner: Observability | None = None,
        extra_exporters: list | None = None,
    ) -> None:
        self.config = config if config is not None else OTelConfig()
        self.setup: TracingSetup | None = None
        if tracer_provider is None:
            self.setup = setup_tracing(
                self.config, extra_exporters=extra_exporters
            )
            tracer_provider = self.setup.provider
        if inner is not None:
            self.metrics = inner.metrics
            inner_tracer = inner.tracer
        else:
            self.metrics = Metrics()
            inner_tracer = None
        self.provider = tracer_provider
        self.tracer = OTelTracer(
            tracer_provider,
            inner=inner_tracer,
            service_name=self.config.service_name,
        )

    @property
    def exporter_names(self) -> list[str]:
        if self.setup is not None:
            return list(self.setup.exporters)
        return []

    def shutdown(self) -> None:
        self.provider.force_flush()
        self.provider.shutdown()


# --- replay ----------------------------------------------------------------


def load_spans_jsonl(path: str | Path) -> list[dict]:
    """Load span records from a JSONL file, validating each line."""
    path = Path(path)
    spans: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSON on line {line_number}: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"line {line_number} is not a JSON object"
                )
            spans.append(record)
    return spans


def _is_hex(value, length: int) -> bool:
    if not isinstance(value, str) or len(value) != length:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def verify_spans(spans: list[dict]) -> dict:
    """Check structural invariants of replayed span records."""
    errors: list[str] = []
    checks = {
        "required_fields": True,
        "unique_span_ids": True,
        "timestamps_ordered": True,
        "durations_consistent": True,
        "parents_resolve": True,
        "single_root_per_trace": True,
        "no_cycles": True,
    }
    seen_ids: set[str] = set()
    by_trace: dict[str, list[dict]] = {}
    for index, span in enumerate(spans):
        label = f"span[{index}]"
        if not isinstance(span, dict):
            errors.append(f"{label}: not an object")
            checks["required_fields"] = False
            continue
        missing = [
            field
            for field in REQUIRED_SPAN_FIELDS
            if field not in span
        ]
        if missing:
            checks["required_fields"] = False
            errors.append(f"{label}: missing fields {missing}")
            continue
        if not _is_hex(span["trace_id"], 32):
            checks["required_fields"] = False
            errors.append(f"{label}: invalid trace_id")
        if not _is_hex(span["span_id"], 16):
            checks["required_fields"] = False
            errors.append(f"{label}: invalid span_id")
        if not isinstance(span["name"], str) or not span["name"]:
            checks["required_fields"] = False
            errors.append(f"{label}: invalid name")
        if not isinstance(span["status"], str) or not span["status"]:
            checks["required_fields"] = False
            errors.append(f"{label}: invalid status")
        if not isinstance(span.get("attributes", {}), dict):
            checks["required_fields"] = False
            errors.append(f"{label}: attributes must be an object")
        span_id = str(span["span_id"])
        if span_id in seen_ids:
            checks["unique_span_ids"] = False
            errors.append(f"{label}: duplicate span_id {span_id}")
        seen_ids.add(span_id)
        start_ns = span["start_time_ns"]
        end_ns = span["end_time_ns"]
        if not isinstance(start_ns, int) or not isinstance(end_ns, int):
            checks["timestamps_ordered"] = False
            errors.append(f"{label}: timestamps must be integers")
        elif end_ns < start_ns:
            checks["timestamps_ordered"] = False
            errors.append(f"{label}: end_time_ns < start_time_ns")
        else:
            expected_ms = (end_ns - start_ns) / 1e6
            recorded_ms = span["duration_ms"]
            if not isinstance(recorded_ms, (int, float)):
                checks["durations_consistent"] = False
                errors.append(f"{label}: duration_ms must be numeric")
            elif abs(float(recorded_ms) - expected_ms) > 1e-3:
                checks["durations_consistent"] = False
                errors.append(
                    f"{label}: duration_ms {recorded_ms} != "
                    f"{expected_ms:.6f}"
                )
        by_trace.setdefault(str(span["trace_id"]), []).append(span)

    for trace_id, trace_spans in by_trace.items():
        ids = {str(span["span_id"]) for span in trace_spans}
        parents: dict[str, str | None] = {}
        roots = 0
        for span in trace_spans:
            span_id = str(span["span_id"])
            parent_id = span.get("parent_span_id")
            if parent_id is None:
                roots += 1
                parents[span_id] = None
            else:
                parent_id = str(parent_id)
                parents[span_id] = parent_id
                if parent_id not in ids:
                    checks["parents_resolve"] = False
                    errors.append(
                        f"trace {trace_id}: span {span_id} has missing "
                        f"parent {parent_id}"
                    )
        if trace_spans and roots != 1:
            checks["single_root_per_trace"] = False
            errors.append(
                f"trace {trace_id}: expected 1 root, found {roots}"
            )
        for span_id in parents:
            seen: set[str] = set()
            current: str | None = span_id
            while current is not None:
                if current in seen:
                    checks["no_cycles"] = False
                    errors.append(
                        f"trace {trace_id}: cycle involving {current}"
                    )
                    break
                seen.add(current)
                current = parents.get(current)
    return {
        "ok": not errors,
        "spans": len(spans),
        "traces": len(by_trace),
        "errors": errors,
        "checks": checks,
    }


def group_spans_by_trace(spans: list[dict]) -> dict[str, list[dict]]:
    """Group span records by trace id, ordered by start time."""
    groups: dict[str, list[dict]] = {}
    for span in spans:
        groups.setdefault(str(span["trace_id"]), []).append(span)
    for trace_spans in groups.values():
        trace_spans.sort(
            key=lambda item: (
                int(item.get("start_time_ns", 0)),
                str(item.get("span_id", "")),
            )
        )
    return groups


def _trace_status(trace_spans: list[dict]) -> str:
    status = "ok"
    for span in trace_spans:
        span_status = str(span.get("status", "ok"))
        if span_status == "error":
            return "error"
        if span_status != "ok" and status == "ok":
            status = span_status
    return status


def _format_attributes(attributes: dict) -> str:
    parts: list[str] = []
    for key in sorted(attributes):
        if key in _RENDER_SKIP_ATTRIBUTES:
            continue
        value = attributes[key]
        if isinstance(value, (list, dict)):
            rendered = json.dumps(value, sort_keys=True)
        else:
            rendered = str(value)
        if len(rendered) > 80:
            rendered = rendered[:77] + "..."
        parts.append(f"{key}={rendered}")
    return " ".join(parts)


def render_trace(trace_id: str, spans: list[dict]) -> str:
    """Re-render one trace as an indented text tree."""
    ordered = sorted(
        spans,
        key=lambda item: (
            int(item.get("start_time_ns", 0)),
            str(item.get("span_id", "")),
        ),
    )
    start_ns = min(
        (int(span.get("start_time_ns", 0)) for span in ordered),
        default=0,
    )
    end_ns = max(
        (int(span.get("end_time_ns", 0)) for span in ordered),
        default=start_ns,
    )
    duration_ms = max(0.0, (end_ns - start_ns) / 1e6)
    root_name = ordered[0].get("name", "trace") if ordered else "trace"
    lines = [
        f"trace {trace_id} ({root_name}) "
        f"spans={len(ordered)} duration_ms={duration_ms:.3f} "
        f"status={_trace_status(ordered)}"
    ]
    by_id = {str(span["span_id"]): span for span in ordered}
    children: dict[str | None, list[dict]] = {}
    for span in ordered:
        parent_id = span.get("parent_span_id")
        if parent_id is not None and str(parent_id) not in by_id:
            parent_id = None
        key = str(parent_id) if parent_id is not None else None
        children.setdefault(key, []).append(span)

    def visit(span: dict, depth: int) -> None:
        attributes = span.get("attributes") or {}
        attr_text = _format_attributes(attributes)
        line = (
            f"{'  ' * depth}{span.get('name', 'span')} "
            f"{float(span.get('duration_ms', 0.0)):.3f}ms "
            f"status={span.get('status', 'ok')}"
        )
        if attr_text:
            line += f" {attr_text}"
        lines.append(line)
        for child in children.get(str(span["span_id"]), []):
            visit(child, depth + 1)

    for root in children.get(None, []):
        visit(root, 1)
    return "\n".join(lines)


def replay_traces(path: str | Path) -> dict:
    """Load a JSONL trace file, verify spans, and re-render every trace."""
    spans = load_spans_jsonl(path)
    verification = verify_spans(spans)
    groups = group_spans_by_trace(spans)
    rendered: list[str] = []
    summaries: list[dict] = []
    for trace_id in sorted(groups):
        trace_spans = groups[trace_id]
        rendered.append(render_trace(trace_id, trace_spans))
        start_ns = min(
            int(span.get("start_time_ns", 0)) for span in trace_spans
        )
        end_ns = max(
            int(span.get("end_time_ns", 0)) for span in trace_spans
        )
        root = next(
            (
                span
                for span in trace_spans
                if span.get("parent_span_id") is None
            ),
            trace_spans[0],
        )
        summaries.append(
            {
                "trace_id": trace_id,
                "name": root.get("name"),
                "spans": len(trace_spans),
                "duration_ms": round(
                    max(0.0, (end_ns - start_ns) / 1e6), 6
                ),
                "status": _trace_status(trace_spans),
            }
        )
    return {
        "jsonl_path": str(path),
        "lines": len(spans),
        "spans": len(spans),
        "traces": len(groups),
        "verification": verification,
        "trace_summaries": summaries,
        "rendered": rendered,
        "rendered_text": "\n".join(rendered),
    }


# --- benchmark -------------------------------------------------------------


def _run_gateway_workload(
    observability: Observability,
    num_requests: int,
    users: int,
    seed: int,
) -> dict:
    config = GatewayConfig(
        rate_limit_per_min=7,
        token_budget_per_user=100,
        cache_similarity_threshold=0.9,
        cache_max_entries=256,
        fallback_timeout_s=5.0,
        tiny_model_max_chars=80,
        seed=seed,
    )
    cache = SemanticCache(
        threshold=config.cache_similarity_threshold,
        max_entries=config.cache_max_entries,
    )
    rate_limiter = TokenBucketRateLimiter(config.rate_limit_per_min)
    budget = UserBudget(config.token_budget_per_user)
    router = Router(config.tiny_model_max_chars)
    primary = StubGenerator(
        answer="Primary stub answer.",
        completion_tokens=10,
        fail_every=5,
    )
    fallback = StubGenerator(
        answer="Fallback stub answer.",
        completion_tokens=10,
    )
    gateway = Gateway(
        primary_generator=primary,
        fallback_generator=fallback,
        config=config,
        observability=observability,
        cache=cache,
        rate_limiter=rate_limiter,
        budget=budget,
        router=router,
    )
    workload = _build_workload(num_requests, users, seed)
    results: list[dict] = []
    expected_by_query: dict[str, str] = {}
    for item in workload:
        expected_by_query[item["query"]] = item["expected_route"]
        results.append(
            gateway.handle(
                item["user_id"], item["query"], max_new_tokens=24
            )
        )
    routes = {"tiny_model": 0, "llm": 0, "cache": 0}
    decisions: list[dict] = []
    correct_decisions = 0
    for result in results:
        route = result["route"]
        if route in routes:
            routes[route] += 1
        if route in {"tiny_model", "llm"}:
            _, reason = router.route(result["query"])
            decisions.append(
                {
                    "query": result["query"],
                    "route": route,
                    "reason": reason,
                }
            )
            if route == expected_by_query.get(result["query"]):
                correct_decisions += 1
    cache_stats = cache.stats()
    cache_lookups = cache_stats["hits"] + cache_stats["misses"]
    cache_hit_rate = (
        cache_stats["hits"] / cache_lookups if cache_lookups else 0.0
    )
    rate_limited_results = [
        result for result in results if result["rate_limited"]
    ]
    budget_results = [
        result for result in results if result["budget_exceeded"]
    ]
    metrics_snapshot = observability.metrics.snapshot()
    return {
        "config": {
            "num_requests": num_requests,
            "users": users,
            "rate_limit_per_min": config.rate_limit_per_min,
            "token_budget_per_user": config.token_budget_per_user,
            "cache_similarity_threshold": (
                config.cache_similarity_threshold
            ),
            "seed": seed,
        },
        "cache": {
            "hits": cache_stats["hits"],
            "misses": cache_stats["misses"],
            "hit_rate": cache_hit_rate,
            "semantic_hits": cache_stats["semantic_hits"],
            "exact_hits": cache_stats["exact_hits"],
        },
        "rate_limit": {
            "allowed": len(results) - len(rate_limited_results),
            "rejected": len(rate_limited_results),
            "rejected_users": len(
                {result["user_id"] for result in rate_limited_results}
            ),
        },
        "budget": {
            "users_over_budget": len(
                {result["user_id"] for result in budget_results}
            ),
            "rejected_requests": len(budget_results),
        },
        "fallback": {
            "primary_calls": primary.calls,
            "fallback_calls": fallback.calls,
            "fallback_successes": fallback.successes,
            "fallback_rate": (
                fallback.calls / primary.calls if primary.calls else 0.0
            ),
        },
        "router": {
            "routes": routes,
            "decisions": decisions,
            "accuracy": (
                correct_decisions / len(decisions)
                if decisions
                else 0.0
            ),
        },
        "metrics": metrics_snapshot,
        "errors": sum(
            1 for result in results if result["error"] is not None
        ),
    }


def _run_nested_demo(observability: OTelObservability) -> dict:
    tracer = observability.tracer
    trace_id = tracer.start_trace(
        "agent.request", {"user_id": "demo_user", "query": "What is a cat?"}
    )
    root = tracer.start_span(
        trace_id,
        "agent.request",
        {"user_id": "demo_user", "route": "tiny_model"},
    )
    retrieval = tracer.start_span(
        trace_id, "retrieval.search", {"top_k": 3}
    )
    time.sleep(0.001)
    tracer.end_span(
        retrieval, status="ok", attributes={"documents": 3, "latency_ms": 1.0}
    )
    generation = tracer.start_span(
        trace_id, "llm.generate", {"model": "tiny-llm-940k"}
    )
    time.sleep(0.002)
    tracer.end_span(
        generation,
        status="ok",
        attributes={"tokens_in": 6, "tokens_out": 12, "latency_ms": 2.0},
    )
    tracer.end_span(
        root,
        status="ok",
        attributes={"tokens_in": 6, "tokens_out": 12, "cached": False},
    )
    return {"trace_id": trace_id}


def run_otel_benchmark(
    num_requests: int = 40,
    users: int = 4,
    seed: int = 1337,
    results_path: str = "reports/phase9_otel_results.json",
    exporter: str = "none",
    otlp_endpoint: str = "http://localhost:4317",
    jsonl_path: str | None = None,
    sample_ratio: float = 1.0,
) -> dict:
    """Trace a gateway workload with OpenTelemetry, persist, and replay."""
    num_requests = int(num_requests)
    users = int(users)
    seed = int(seed)
    if num_requests < 0:
        raise ValueError("num_requests must be non-negative")
    if users <= 0:
        raise ValueError("users must be positive")
    if exporter not in VALID_EXPORTERS:
        raise ValueError(
            f"exporter must be one of {VALID_EXPORTERS}, got {exporter!r}"
        )
    temp_dir = None
    if not jsonl_path:
        temp_dir = tempfile.TemporaryDirectory(
            prefix="tiny_llm_otel_"
        )
        jsonl_path = str(
            Path(temp_dir.name) / "phase9_traces.jsonl"
        )
    config = OTelConfig(
        service_name="tiny-llm",
        exporter=exporter,
        otlp_endpoint=otlp_endpoint,
        jsonl_path=jsonl_path,
        sample_ratio=sample_ratio,
        batch=False,
        seed=seed,
    )
    observability = OTelObservability(config)
    try:
        gateway_section = _run_gateway_workload(
            observability, num_requests, users, seed
        )
        gateway_traces = observability.tracer.traces()
        gateway_span_count = sum(
            len(trace["spans"]) for trace in gateway_traces
        )
        nested = _run_nested_demo(observability)
        observability.provider.force_flush()
        replay = replay_traces(jsonl_path)
        nested_rendered = ""
        for trace_id, trace_spans in group_spans_by_trace(
            load_spans_jsonl(jsonl_path)
        ).items():
            if any(
                span.get("attributes", {}).get("tiny_llm.trace_id")
                == nested["trace_id"]
                for span in trace_spans
            ):
                nested_rendered = render_trace(trace_id, trace_spans)
                break
        nested["rendered"] = nested_rendered
        metrics_snapshot = observability.metrics.snapshot()
    finally:
        observability.shutdown()
        if temp_dir is not None:
            temp_dir.cleanup()
    verification = replay["verification"]
    summary = {
        "traces": replay["traces"],
        "spans": replay["spans"],
        "jsonl_lines": replay["lines"],
        "replay_verified": verification["ok"],
        "replay_errors": len(verification["errors"]),
        "gateway_requests": num_requests,
        "gateway_traces": len(gateway_traces),
        "gateway_spans": gateway_span_count,
        "cache_hit_rate": gateway_section["cache"]["hit_rate"],
        "rate_limited": gateway_section["rate_limit"]["rejected"],
        "fallbacks": gateway_section["fallback"]["fallback_calls"],
        "router_accuracy": gateway_section["router"]["accuracy"],
        "p95_latency_ms": metrics_snapshot["latency_ms_p95"],
        "exporters": observability.exporter_names,
    }
    verdict = (
        f"OpenTelemetry exported {replay['spans']} spans across "
        f"{replay['traces']} traces to JSONL; replay verified "
        f"{replay['spans']}/{replay['spans']} spans with "
        f"{len(verification['errors'])} errors."
    )
    payload = {
        "verdict": verdict,
        "summary": summary,
        "config": {
            "num_requests": num_requests,
            "users": users,
            "seed": seed,
            "service_name": config.service_name,
            "exporter": exporter,
            "otlp_endpoint": otlp_endpoint,
            "jsonl_path": jsonl_path,
            "sample_ratio": config.sample_ratio,
        },
        "otel": {
            "service_name": config.service_name,
            "exporters": observability.exporter_names,
            "sampler": (
                "always_on"
                if config.sample_ratio >= 1.0
                else (
                    "always_off"
                    if config.sample_ratio <= 0.0
                    else f"traceidratio:{config.sample_ratio}"
                )
            ),
            "jsonl_lines": replay["lines"],
            "phase8_traces": len(gateway_traces) + 1,
            "phase8_spans": gateway_span_count + 3,
        },
        "gateway": gateway_section,
        "nested_demo": nested,
        "replay": {
            "jsonl_path": replay["jsonl_path"],
            "lines": replay["lines"],
            "spans": replay["spans"],
            "traces": replay["traces"],
            "verification": verification,
            "trace_summaries": replay["trace_summaries"],
            "rendered_sample": replay["rendered"][:3],
        },
        "caveats": [
            "The gateway workload uses deterministic stub generators; "
            "the tracing layer is independent of the generator backend.",
            "The JSONL file is written to a temporary directory unless "
            "--jsonl is provided.",
            "OTLP export is configured but not exercised unless "
            "--exporter otlp points at a reachable collector.",
        ],
    }
    if results_path:
        path = Path(results_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Phase 9 OpenTelemetry tracing and replay benchmark."
        )
    )
    parser.add_argument(
        "--num-requests",
        type=int,
        default=40,
        help="number of gateway requests (default: 40)",
    )
    parser.add_argument(
        "--users",
        type=int,
        default=4,
        help="number of simulated users (default: 4)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="random seed (default: 1337)",
    )
    parser.add_argument(
        "--exporter",
        choices=VALID_EXPORTERS,
        default="none",
        help="additional span exporter (default: none)",
    )
    parser.add_argument(
        "--otlp-endpoint",
        default="http://localhost:4317",
        help="OTLP gRPC endpoint (default: http://localhost:4317)",
    )
    parser.add_argument(
        "--jsonl",
        default="",
        help="path for persisted spans (default: temporary file)",
    )
    parser.add_argument(
        "--sample-ratio",
        type=float,
        default=1.0,
        help="trace sampling ratio in [0, 1] (default: 1.0)",
    )
    parser.add_argument(
        "--results",
        default="reports/phase9_otel_results.json",
        help=(
            "path for the results JSON "
            "(default: reports/phase9_otel_results.json)"
        ),
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        results = run_otel_benchmark(
            num_requests=args.num_requests,
            users=args.users,
            seed=args.seed,
            results_path=args.results,
            exporter=args.exporter,
            otlp_endpoint=args.otlp_endpoint,
            jsonl_path=args.jsonl or None,
            sample_ratio=args.sample_ratio,
        )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from None
    summary = results["summary"]
    print(f"Wrote OpenTelemetry results: {args.results}")
    print(
        f"traces={summary['traces']} "
        f"spans={summary['spans']} "
        f"jsonl_lines={summary['jsonl_lines']} "
        f"replay_verified={summary['replay_verified']} "
        f"replay_errors={summary['replay_errors']} "
        f"p95_latency_ms={summary['p95_latency_ms']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
