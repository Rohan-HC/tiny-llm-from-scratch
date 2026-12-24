from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
from prometheus_client import CollectorRegistry

from tiny_llm.observability import Metrics, Observability, Span, Tracer


# --- Span ------------------------------------------------------------------


def test_span_duration_and_to_dict():
    span = Span(
        trace_id="trace-1",
        span_id="span-1",
        name="generate",
        start_time=10.0,
        end_time=10.25,
        attributes={"model": "tiny"},
        status="ok",
    )
    assert span.duration_ms() == pytest.approx(250.0)
    payload = span.to_dict()
    assert set(payload) == {
        "trace_id",
        "span_id",
        "name",
        "start_time",
        "end_time",
        "duration_ms",
        "attributes",
        "status",
    }
    assert payload["trace_id"] == "trace-1"
    assert payload["span_id"] == "span-1"
    assert payload["name"] == "generate"
    assert payload["start_time"] == 10.0
    assert payload["end_time"] == 10.25
    assert payload["duration_ms"] == pytest.approx(250.0)
    assert payload["attributes"] == {"model": "tiny"}
    assert payload["status"] == "ok"


def test_span_unfinished_duration_is_zero():
    span = Span("t", "s", "op", start_time=5.0)
    assert span.end_time is None
    assert span.duration_ms() == 0.0
    assert span.to_dict()["end_time"] is None
    assert span.to_dict()["duration_ms"] == 0.0


def test_span_default_attributes_are_independent():
    first = Span("t1", "s1", "a", start_time=1.0)
    second = Span("t2", "s2", "b", start_time=2.0)
    first.attributes["k"] = "v"
    assert second.attributes == {}
    assert first.status == "ok"


# --- Tracer ----------------------------------------------------------------


def test_start_trace_returns_hex_uuid():
    tracer = Tracer()
    trace_id = tracer.start_trace("request")
    assert isinstance(trace_id, str)
    assert len(trace_id) == 32
    int(trace_id, 16)


def test_start_and_end_span_records_trace():
    tracer = Tracer()
    trace_id = tracer.start_trace("request", {"user": "u1"})
    span = tracer.start_span(trace_id, "work", {"step": 1})
    assert span.trace_id == trace_id
    assert span.name == "work"
    assert span.attributes == {"step": 1}
    assert span.end_time is None
    tracer.end_span(span, status="ok", attributes={"result": "done"})
    assert span.end_time is not None
    assert span.attributes == {"step": 1, "result": "done"}
    traces = tracer.traces()
    assert len(traces) == 1
    trace = traces[0]
    assert set(trace) == {
        "trace_id",
        "name",
        "spans",
        "duration_ms",
        "status",
    }
    assert trace["trace_id"] == trace_id
    assert trace["name"] == "request"
    assert trace["status"] == "ok"
    assert trace["duration_ms"] >= 0.0
    assert len(trace["spans"]) == 1
    assert trace["spans"][0]["span_id"] == span.span_id
    assert trace["spans"][0]["attributes"] == {
        "step": 1,
        "result": "done",
    }


def test_end_span_merges_attributes_without_replacing():
    tracer = Tracer()
    trace_id = tracer.start_trace("request")
    span = tracer.start_span(trace_id, "work", {"a": 1})
    tracer.end_span(span, attributes={"b": 2})
    assert span.attributes == {"a": 1, "b": 2}


def test_trace_status_error_when_span_errors():
    tracer = Tracer()
    trace_id = tracer.start_trace("request")
    span = tracer.start_span(trace_id, "work")
    tracer.end_span(span, status="error")
    trace = tracer.get_trace(trace_id)
    assert trace is not None
    assert trace["status"] == "error"
    assert trace["spans"][0]["status"] == "error"


def test_trace_status_uses_non_ok_span_status():
    tracer = Tracer()
    trace_id = tracer.start_trace("request")
    first = tracer.start_span(trace_id, "first")
    second = tracer.start_span(trace_id, "second")
    tracer.end_span(first, status="blocked")
    tracer.end_span(second, status="ok")
    trace = tracer.get_trace(trace_id)
    assert trace is not None
    assert trace["status"] == "blocked"


def test_error_status_wins_over_other_non_ok_statuses():
    tracer = Tracer()
    trace_id = tracer.start_trace("request")
    first = tracer.start_span(trace_id, "first")
    second = tracer.start_span(trace_id, "second")
    tracer.end_span(first, status="blocked")
    tracer.end_span(second, status="error")
    trace = tracer.get_trace(trace_id)
    assert trace is not None
    assert trace["status"] == "error"


def test_multiple_spans_trace_duration_uses_latest_end():
    tracer = Tracer()
    trace_id = tracer.start_trace("request")
    first = tracer.start_span(trace_id, "first")
    time.sleep(0.01)
    tracer.end_span(first)
    second = tracer.start_span(trace_id, "second")
    time.sleep(0.02)
    tracer.end_span(second)
    trace = tracer.get_trace(trace_id)
    assert trace is not None
    assert trace["duration_ms"] >= 25.0
    assert trace["duration_ms"] >= trace["spans"][1]["duration_ms"]
    assert len(trace["spans"]) == 2


def test_get_trace_missing_returns_none():
    assert Tracer().get_trace("missing") is None


def test_clear_removes_traces():
    tracer = Tracer()
    trace_id = tracer.start_trace("request")
    tracer.start_span(trace_id, "work")
    assert len(tracer.traces()) == 1
    tracer.clear()
    assert tracer.traces() == []
    assert tracer.get_trace(trace_id) is None


def test_max_traces_evicts_oldest():
    tracer = Tracer(max_traces=2)
    first = tracer.start_trace("one")
    second = tracer.start_trace("two")
    third = tracer.start_trace("three")
    traces = tracer.traces()
    assert [trace["trace_id"] for trace in traces] == [second, third]
    assert tracer.get_trace(first) is None
    assert tracer.get_trace(second) is not None
    assert tracer.get_trace(third) is not None


def test_start_span_unknown_trace_creates_trace():
    tracer = Tracer()
    span = tracer.start_span("custom-trace", "work", {"k": "v"})
    trace = tracer.get_trace("custom-trace")
    assert trace is not None
    assert trace["name"] == "work"
    assert len(trace["spans"]) == 1
    assert trace["spans"][0]["span_id"] == span.span_id


def test_span_ids_are_unique():
    tracer = Tracer()
    trace_id = tracer.start_trace("request")
    spans = [tracer.start_span(trace_id, f"span-{i}") for i in range(5)]
    assert len({span.span_id for span in spans}) == 5
    assert all(span.span_id != trace_id for span in spans)


def test_traces_returns_copies():
    tracer = Tracer()
    trace_id = tracer.start_trace("request")
    span = tracer.start_span(trace_id, "work", {"k": "v"})
    tracer.end_span(span)
    trace = tracer.get_trace(trace_id)
    assert trace is not None
    trace["spans"][0]["attributes"]["k"] = "mutated"
    trace["name"] = "mutated"
    fresh = tracer.get_trace(trace_id)
    assert fresh is not None
    assert fresh["name"] == "request"
    assert fresh["spans"][0]["attributes"]["k"] == "v"


# --- Metrics ---------------------------------------------------------------


def test_metrics_snapshot_initial():
    metrics = Metrics()
    assert metrics.snapshot() == {
        "requests_total": 0,
        "cache_hits": 0,
        "cache_misses": 0,
        "rate_limited": 0,
        "fallbacks": 0,
        "tokens_in": 0,
        "tokens_out": 0,
        "cost_usd": 0.0,
        "latency_ms_p50": 0.0,
        "latency_ms_p95": 0.0,
        "flags": {},
    }


def test_record_request_updates_snapshot():
    metrics = Metrics()
    metrics.record_request(
        "chat",
        "ok",
        0.2,
        tokens_in=10,
        tokens_out=5,
        cost_usd=0.001,
    )
    snapshot = metrics.snapshot()
    assert snapshot["requests_total"] == 1
    assert snapshot["tokens_in"] == 10
    assert snapshot["tokens_out"] == 5
    assert snapshot["cost_usd"] == pytest.approx(0.001)
    assert snapshot["latency_ms_p50"] == pytest.approx(200.0)
    assert snapshot["latency_ms_p95"] == pytest.approx(200.0)


def test_record_request_accumulates_across_routes():
    metrics = Metrics()
    metrics.record_request(
        "tiny_model",
        "ok",
        0.1,
        tokens_in=4,
        tokens_out=2,
        cost_usd=0.0001,
    )
    metrics.record_request("llm", "error", 0.3)
    metrics.record_request("cache", "ok", 0.0)
    snapshot = metrics.snapshot()
    assert snapshot["requests_total"] == 3
    assert snapshot["tokens_in"] == 4
    assert snapshot["tokens_out"] == 2
    assert snapshot["cost_usd"] == pytest.approx(0.0001)


def test_latency_percentiles_linear_interpolation():
    metrics = Metrics()
    for latency in (0.1, 0.2, 0.3, 0.4):
        metrics.record_request("chat", "ok", latency)
    snapshot = metrics.snapshot()
    assert snapshot["latency_ms_p50"] == pytest.approx(250.0)
    assert snapshot["latency_ms_p95"] == pytest.approx(385.0)


def test_latency_percentiles_single_value():
    metrics = Metrics()
    metrics.record_request("chat", "ok", 0.05)
    snapshot = metrics.snapshot()
    assert snapshot["latency_ms_p50"] == pytest.approx(50.0)
    assert snapshot["latency_ms_p95"] == pytest.approx(50.0)


def test_record_cache_events():
    metrics = Metrics()
    metrics.record_cache("hit")
    metrics.record_cache("hit")
    metrics.record_cache("miss")
    metrics.record_cache("store")
    snapshot = metrics.snapshot()
    assert snapshot["cache_hits"] == 2
    assert snapshot["cache_misses"] == 1
    rendered = metrics.render_prometheus()
    assert 'cache_events_total{event="hit"} 2.0' in rendered
    assert 'cache_events_total{event="miss"} 1.0' in rendered
    assert 'cache_events_total{event="store"} 1.0' in rendered


def test_record_cache_invalid_event_raises():
    metrics = Metrics()
    with pytest.raises(ValueError):
        metrics.record_cache("bogus")


def test_record_rate_limited_fallback_and_flags():
    metrics = Metrics()
    metrics.record_rate_limited()
    metrics.record_rate_limited()
    metrics.record_fallback()
    metrics.record_flag("pii_redacted")
    metrics.record_flag("pii_redacted")
    metrics.record_flag("canary_leak")
    snapshot = metrics.snapshot()
    assert snapshot["rate_limited"] == 2
    assert snapshot["fallbacks"] == 1
    assert snapshot["flags"] == {"pii_redacted": 2, "canary_leak": 1}


def test_render_prometheus_contains_metric_names():
    metrics = Metrics()
    metrics.record_request("chat", "ok", 0.1, tokens_in=1, tokens_out=1, cost_usd=0.01)
    metrics.record_cache("hit")
    metrics.record_rate_limited()
    metrics.record_fallback()
    metrics.record_flag("pii_redacted")
    rendered = metrics.render_prometheus()
    assert isinstance(rendered, str)
    for name in (
        "requests_total",
        "request_latency_seconds",
        "tokens_total",
        "cost_usd_total",
        "cache_events_total",
        "rate_limited_total",
        "fallback_total",
        "guardrail_flags_total",
    ):
        assert name in rendered
    assert 'requests_total{route="chat",status="ok"} 1.0' in rendered
    assert 'tokens_total{direction="in"} 1.0' in rendered
    assert 'tokens_total{direction="out"} 1.0' in rendered
    assert 'guardrail_flags_total{flag="pii_redacted"} 1.0' in rendered


def test_custom_registry_is_used():
    registry = CollectorRegistry()
    metrics = Metrics(registry=registry)
    assert metrics.registry is registry
    metrics.record_request("chat", "ok", 0.1)
    assert "requests_total" in metrics.render_prometheus()
    assert registry.get_sample_value(
        "requests_total", {"route": "chat", "status": "ok"}
    ) == 1.0


def test_metrics_instances_use_separate_registries():
    first = Metrics()
    second = Metrics()
    first.record_request("chat", "ok", 0.1)
    assert first.snapshot()["requests_total"] == 1
    assert second.snapshot()["requests_total"] == 0


def test_record_request_clamps_negative_values():
    metrics = Metrics()
    metrics.record_request(
        "chat",
        "ok",
        -1.0,
        tokens_in=-5,
        tokens_out=-2,
        cost_usd=-1.0,
    )
    snapshot = metrics.snapshot()
    assert snapshot["requests_total"] == 1
    assert snapshot["tokens_in"] == 0
    assert snapshot["tokens_out"] == 0
    assert snapshot["cost_usd"] == 0.0
    assert snapshot["latency_ms_p50"] == 0.0


# --- Observability ---------------------------------------------------------


def _agent_response(**overrides):
    defaults = {
        "query": "What is a cat?",
        "answer": "A small animal.",
        "citations": [],
        "tool_calls": [],
        "attempts": 1,
        "blocked": False,
        "block_reason": None,
        "flags": [],
        "quarantined": [],
        "documents": [],
        "usage": {
            "tokens_in": 12,
            "tokens_out": 8,
            "cost_usd": 0.000018,
        },
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_trace_request_with_agent_response_like():
    obs = Observability()
    response = _agent_response(flags=["pii_redacted", "external_url"])
    result, trace = obs.trace_request(
        "agent.run", lambda: response, {"user": "u1"}
    )
    assert result is response
    assert trace["name"] == "agent.run"
    assert trace["status"] == "ok"
    assert len(trace["spans"]) == 1
    span = trace["spans"][0]
    assert span["name"] == "agent.run"
    assert span["status"] == "ok"
    assert span["attributes"]["user"] == "u1"
    assert span["attributes"]["route"] == "agent.run"
    assert span["attributes"]["tokens_in"] == 12
    assert span["attributes"]["tokens_out"] == 8
    assert span["attributes"]["cost_usd"] == pytest.approx(0.000018)
    assert span["attributes"]["flags"] == ["pii_redacted", "external_url"]
    snapshot = obs.metrics.snapshot()
    assert snapshot["requests_total"] == 1
    assert snapshot["tokens_in"] == 12
    assert snapshot["tokens_out"] == 8
    assert snapshot["cost_usd"] == pytest.approx(0.000018)
    assert snapshot["flags"] == {"pii_redacted": 1, "external_url": 1}
    assert snapshot["latency_ms_p50"] >= 0.0


def test_trace_request_with_dict_result():
    obs = Observability()
    result = {
        "route": "cache",
        "answer": "cached",
        "cached": True,
        "usage": {"tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0},
        "flags": [],
    }
    returned, trace = obs.trace_request("gateway.handle", lambda: result)
    assert returned is result
    span = trace["spans"][0]
    assert span["attributes"]["route"] == "cache"
    assert span["attributes"]["cached"] is True
    assert span["status"] == "ok"
    assert obs.metrics.snapshot()["requests_total"] == 1


def test_trace_request_with_plain_result():
    obs = Observability()
    result, trace = obs.trace_request("noop", lambda: 42)
    assert result == 42
    assert trace["status"] == "ok"
    assert trace["spans"][0]["attributes"]["tokens_in"] == 0
    assert obs.metrics.snapshot()["requests_total"] == 1


def test_trace_request_records_exception_and_reraises():
    obs = Observability()

    def boom():
        raise ValueError("bad input")

    with pytest.raises(ValueError, match="bad input"):
        obs.trace_request("agent.run", boom)
    traces = obs.tracer.traces()
    assert len(traces) == 1
    trace = traces[0]
    assert trace["status"] == "error"
    span = trace["spans"][0]
    assert span["status"] == "error"
    assert span["attributes"]["error"] == "bad input"
    assert span["attributes"]["error_type"] == "ValueError"
    snapshot = obs.metrics.snapshot()
    assert snapshot["requests_total"] == 1
    assert snapshot["tokens_in"] == 0


def test_trace_request_blocked_response_status():
    obs = Observability()
    response = _agent_response(
        blocked=True,
        block_reason="prompt injection detected",
        flags=["prompt_injection"],
        usage={"tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0},
    )
    _, trace = obs.trace_request("agent.run", lambda: response)
    assert trace["status"] == "blocked"
    span = trace["spans"][0]
    assert span["status"] == "blocked"
    assert span["attributes"]["blocked"] is True
    assert obs.metrics.snapshot()["flags"] == {"prompt_injection": 1}


def test_trace_request_error_dict_status():
    obs = Observability()
    result = {
        "route": "llm",
        "error": "primary failed",
        "usage": {"tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0},
    }
    _, trace = obs.trace_request("gateway.handle", lambda: result)
    assert trace["status"] == "error"
    assert trace["spans"][0]["attributes"]["error"] == "primary failed"


def test_trace_request_rate_limited_and_budget_statuses():
    obs = Observability()
    rate_limited = {
        "route": "rate_limited",
        "rate_limited": True,
        "usage": {"tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0},
    }
    _, trace = obs.trace_request("gateway.handle", lambda: rate_limited)
    assert trace["status"] == "rate_limited"
    assert trace["spans"][0]["attributes"]["rate_limited"] is True

    budget_exceeded = {
        "route": "budget_exceeded",
        "budget_exceeded": True,
        "usage": {"tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0},
    }
    _, trace = obs.trace_request("gateway.handle", lambda: budget_exceeded)
    assert trace["status"] == "budget_exceeded"
    assert trace["spans"][0]["attributes"]["budget_exceeded"] is True


def test_trace_request_usage_object_attributes():
    obs = Observability()
    response = SimpleNamespace(
        usage=SimpleNamespace(tokens_in=3, tokens_out=4, cost_usd=0.5),
        flags=None,
    )
    _, trace = obs.trace_request("agent.run", lambda: response)
    span = trace["spans"][0]
    assert span["attributes"]["tokens_in"] == 3
    assert span["attributes"]["tokens_out"] == 4
    assert span["attributes"]["cost_usd"] == pytest.approx(0.5)
    assert span["attributes"]["flags"] == []


def test_trace_request_latency_measured():
    obs = Observability()

    def slow():
        time.sleep(0.02)
        return "done"

    _, trace = obs.trace_request("slow", slow)
    assert trace["duration_ms"] >= 10.0
    assert trace["spans"][0]["duration_ms"] >= 10.0
    assert obs.metrics.snapshot()["latency_ms_p50"] >= 10.0


def test_trace_request_returns_trace_from_tracer():
    obs = Observability()
    _, trace = obs.trace_request("work", lambda: None)
    stored = obs.tracer.get_trace(trace["trace_id"])
    assert stored == trace
