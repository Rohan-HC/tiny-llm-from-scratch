"""Observability primitives for the Phase 8 production layer.

Provides lightweight in-process tracing (``Tracer`` / ``Span``), Prometheus
metrics (``Metrics``), and an ``Observability`` facade that wraps a callable,
records a trace with a span, and updates request, token, cost, flag, and
latency metrics from an ``AgentResponse``-like result.
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)

__all__ = ["Metrics", "Observability", "Span", "Tracer"]

_MAX_LATENCY_SAMPLES = 10000


def _quantile(values: list[float], q: float) -> float:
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
    return float(
        ordered[lower] + fraction * (ordered[upper] - ordered[lower])
    )


def _field(obj, key: str, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _usage_field(usage, key: str, default):
    if usage is None:
        return default
    if isinstance(usage, dict):
        value = usage.get(key, default)
    else:
        value = getattr(usage, key, default)
    return default if value is None else value


def _as_int(value) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _as_float(value) -> float:
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return 0.0


def _extract_flags(result) -> list[str]:
    value = _field(result, "flags", None)
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(flag) for flag in value]
    return [str(value)]


@dataclass
class Span:
    """One timed operation inside a trace."""

    trace_id: str
    span_id: str
    name: str
    start_time: float
    end_time: float | None = None
    attributes: dict = field(default_factory=dict)
    status: str = "ok"

    def duration_ms(self) -> float:
        if self.end_time is None:
            return 0.0
        return max(0.0, (self.end_time - self.start_time) * 1000.0)

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "name": self.name,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_ms": self.duration_ms(),
            "attributes": dict(self.attributes),
            "status": self.status,
        }


@dataclass
class _Trace:
    trace_id: str
    name: str
    start_time: float
    attributes: dict = field(default_factory=dict)
    spans: list[Span] = field(default_factory=list)


class Tracer:
    """In-process trace/span recorder with bounded trace retention."""

    def __init__(self, max_traces: int = 1000) -> None:
        self.max_traces = int(max_traces)
        self._traces: dict[str, _Trace] = {}
        self._lock = threading.Lock()

    def _evict_if_needed(self) -> None:
        while len(self._traces) >= self.max_traces:
            oldest = next(iter(self._traces))
            del self._traces[oldest]

    def start_trace(
        self, name: str, attributes: dict | None = None
    ) -> str:
        trace_id = uuid.uuid4().hex
        with self._lock:
            if self.max_traces > 0:
                self._evict_if_needed()
                self._traces[trace_id] = _Trace(
                    trace_id=trace_id,
                    name=name,
                    start_time=time.time(),
                    attributes=dict(attributes or {}),
                )
        return trace_id

    def start_span(
        self,
        trace_id: str,
        name: str,
        attributes: dict | None = None,
    ) -> Span:
        now = time.time()
        span = Span(
            trace_id=trace_id,
            span_id=uuid.uuid4().hex,
            name=name,
            start_time=now,
            attributes=dict(attributes or {}),
        )
        with self._lock:
            trace = self._traces.get(trace_id)
            if trace is None and self.max_traces > 0:
                self._evict_if_needed()
                trace = _Trace(
                    trace_id=trace_id,
                    name=name,
                    start_time=now,
                )
                self._traces[trace_id] = trace
            if trace is not None:
                trace.spans.append(span)
        return span

    def end_span(
        self,
        span: Span,
        status: str = "ok",
        attributes: dict | None = None,
    ) -> None:
        with self._lock:
            span.end_time = time.time()
            span.status = status
            if attributes:
                span.attributes.update(attributes)

    def _trace_to_dict(self, trace: _Trace) -> dict:
        ended = [
            span.end_time
            for span in trace.spans
            if span.end_time is not None
        ]
        duration_ms = 0.0
        if ended:
            duration_ms = max(
                0.0, (max(ended) - trace.start_time) * 1000.0
            )
        status = "ok"
        for span in trace.spans:
            if span.status == "error":
                status = "error"
                break
            if span.status != "ok" and status == "ok":
                status = span.status
        return {
            "trace_id": trace.trace_id,
            "name": trace.name,
            "spans": [span.to_dict() for span in trace.spans],
            "duration_ms": duration_ms,
            "status": status,
        }

    def traces(self) -> list[dict]:
        with self._lock:
            return [
                self._trace_to_dict(trace)
                for trace in self._traces.values()
            ]

    def get_trace(self, trace_id: str) -> dict | None:
        with self._lock:
            trace = self._traces.get(trace_id)
            if trace is None:
                return None
            return self._trace_to_dict(trace)

    def clear(self) -> None:
        with self._lock:
            self._traces.clear()


class Metrics:
    """Prometheus metrics plus an in-memory snapshot for reports."""

    def __init__(self, registry=None) -> None:
        self.registry = (
            registry if registry is not None else CollectorRegistry()
        )
        self.requests_total = Counter(
            "requests_total",
            "Total requests by route and status.",
            ["route", "status"],
            registry=self.registry,
        )
        self.request_latency_seconds = Histogram(
            "request_latency_seconds",
            "Request latency in seconds.",
            registry=self.registry,
        )
        self.tokens_total = Counter(
            "tokens_total",
            "Total tokens processed by direction.",
            ["direction"],
            registry=self.registry,
        )
        self.cost_usd_total = Counter(
            "cost_usd_total",
            "Total estimated cost in USD.",
            registry=self.registry,
        )
        self.cache_events_total = Counter(
            "cache_events_total",
            "Semantic cache events by type.",
            ["event"],
            registry=self.registry,
        )
        self.rate_limited_total = Counter(
            "rate_limited_total",
            "Total requests rejected by the rate limiter.",
            registry=self.registry,
        )
        self.fallback_total = Counter(
            "fallback_total",
            "Total fallback generator invocations.",
            registry=self.registry,
        )
        self.guardrail_flags_total = Counter(
            "guardrail_flags_total",
            "Total guardrail flags raised by flag name.",
            ["flag"],
            registry=self.registry,
        )
        self._lock = threading.Lock()
        self._requests_total = 0
        self._cache_hits = 0
        self._cache_misses = 0
        self._rate_limited = 0
        self._fallbacks = 0
        self._tokens_in = 0
        self._tokens_out = 0
        self._cost_usd = 0.0
        self._latencies: deque[float] = deque(
            maxlen=_MAX_LATENCY_SAMPLES
        )
        self._flags: dict[str, int] = {}

    def record_request(
        self,
        route: str,
        status: str,
        latency_s: float,
        tokens_in: int = 0,
        tokens_out: int = 0,
        cost_usd: float = 0.0,
    ) -> None:
        route = str(route)
        status = str(status)
        latency = max(0.0, float(latency_s))
        tokens_in = _as_int(tokens_in)
        tokens_out = _as_int(tokens_out)
        cost = _as_float(cost_usd)
        self.requests_total.labels(route=route, status=status).inc()
        self.request_latency_seconds.observe(latency)
        self.tokens_total.labels(direction="in").inc(tokens_in)
        self.tokens_total.labels(direction="out").inc(tokens_out)
        self.cost_usd_total.inc(cost)
        with self._lock:
            self._requests_total += 1
            self._tokens_in += tokens_in
            self._tokens_out += tokens_out
            self._cost_usd += cost
            self._latencies.append(latency)

    def record_cache(self, event: str) -> None:
        event = str(event)
        if event not in {"hit", "miss", "store"}:
            raise ValueError(f"unknown cache event: {event!r}")
        self.cache_events_total.labels(event=event).inc()
        with self._lock:
            if event == "hit":
                self._cache_hits += 1
            elif event == "miss":
                self._cache_misses += 1

    def record_rate_limited(self) -> None:
        self.rate_limited_total.inc()
        with self._lock:
            self._rate_limited += 1

    def record_fallback(self) -> None:
        self.fallback_total.inc()
        with self._lock:
            self._fallbacks += 1

    def record_flag(self, flag: str) -> None:
        flag = str(flag)
        self.guardrail_flags_total.labels(flag=flag).inc()
        with self._lock:
            self._flags[flag] = self._flags.get(flag, 0) + 1

    def snapshot(self) -> dict:
        with self._lock:
            latencies = sorted(self._latencies)
            p50 = _quantile(latencies, 0.50) * 1000.0
            p95 = _quantile(latencies, 0.95) * 1000.0
            return {
                "requests_total": self._requests_total,
                "cache_hits": self._cache_hits,
                "cache_misses": self._cache_misses,
                "rate_limited": self._rate_limited,
                "fallbacks": self._fallbacks,
                "tokens_in": self._tokens_in,
                "tokens_out": self._tokens_out,
                "cost_usd": round(self._cost_usd, 10),
                "latency_ms_p50": round(p50, 6),
                "latency_ms_p95": round(p95, 6),
                "flags": dict(self._flags),
            }

    def render_prometheus(self) -> str:
        return generate_latest(self.registry).decode("utf-8")


class Observability:
    """Facade combining a :class:`Tracer` and :class:`Metrics`."""

    def __init__(self) -> None:
        self.tracer = Tracer()
        self.metrics = Metrics()

    def trace_request(
        self,
        name: str,
        fn,
        attributes: dict | None = None,
    ) -> tuple[object, dict]:
        start = time.perf_counter()
        trace_id = self.tracer.start_trace(name, attributes)
        span = self.tracer.start_span(trace_id, name, attributes)
        try:
            result = fn()
        except BaseException as exc:
            elapsed = time.perf_counter() - start
            self.tracer.end_span(
                span,
                status="error",
                attributes={
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "latency_ms": elapsed * 1000.0,
                },
            )
            self.metrics.record_request(
                route=name, status="error", latency_s=elapsed
            )
            raise
        elapsed = time.perf_counter() - start
        usage = _field(result, "usage", None)
        tokens_in = _as_int(_usage_field(usage, "tokens_in", 0))
        tokens_out = _as_int(_usage_field(usage, "tokens_out", 0))
        cost_usd = _as_float(_usage_field(usage, "cost_usd", 0.0))
        flags = _extract_flags(result)
        error = _field(result, "error", None)
        blocked = bool(_field(result, "blocked", False))
        rate_limited = bool(_field(result, "rate_limited", False))
        budget_exceeded = bool(_field(result, "budget_exceeded", False))
        if error:
            status = "error"
        elif blocked:
            status = "blocked"
        elif rate_limited:
            status = "rate_limited"
        elif budget_exceeded:
            status = "budget_exceeded"
        else:
            status = "ok"
        route = _field(result, "route", None) or name
        route = str(route)
        for flag in flags:
            self.metrics.record_flag(flag)
        self.metrics.record_request(
            route=route,
            status=status,
            latency_s=elapsed,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost_usd,
        )
        span_attributes = {
            "route": route,
            "status": status,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cost_usd": cost_usd,
            "flags": flags,
            "latency_ms": elapsed * 1000.0,
        }
        if error:
            span_attributes["error"] = str(error)
        for key in (
            "cached",
            "fallback_used",
            "rate_limited",
            "budget_exceeded",
            "blocked",
        ):
            value = _field(result, key, None)
            if value is not None:
                span_attributes[key] = bool(value)
        self.tracer.end_span(
            span, status=status, attributes=span_attributes
        )
        trace = self.tracer.get_trace(trace_id)
        if trace is None:
            trace = {
                "trace_id": trace_id,
                "name": name,
                "spans": [span.to_dict()],
                "duration_ms": span.duration_ms(),
                "status": status,
            }
        return result, trace
