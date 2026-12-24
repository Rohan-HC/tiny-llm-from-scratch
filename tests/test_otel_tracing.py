"""Tests for Phase 9 OpenTelemetry tracing, JSONL persistence, and replay."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from tiny_llm import otel_tracing as otel_module
from tiny_llm.observability import Observability
from tiny_llm.otel_tracing import (
    JSONLSpanExporter,
    OTelConfig,
    OTelObservability,
    OTelTracer,
    build_parser,
    build_tracer_provider,
    group_spans_by_trace,
    load_spans_jsonl,
    main,
    render_trace,
    replay_traces,
    run_otel_benchmark,
    setup_tracing,
    span_to_record,
    verify_spans,
)


# --- helpers ---------------------------------------------------------------


def _record(
    trace_id: str = "a" * 32,
    span_id: str = "b" * 16,
    parent_span_id: str | None = None,
    name: str = "op",
    start_ns: int = 1_000_000_000,
    end_ns: int = 1_002_000_000,
    status: str = "ok",
    attributes: dict | None = None,
) -> dict:
    return {
        "trace_id": trace_id,
        "span_id": span_id,
        "parent_span_id": parent_span_id,
        "name": name,
        "start_time_ns": start_ns,
        "end_time_ns": end_ns,
        "duration_ms": (end_ns - start_ns) / 1e6,
        "attributes": attributes or {},
        "status": status,
        "otel_status": "error" if status == "error" else "ok",
        "service_name": "tiny-llm",
    }


def _make_tracer(tmp_path: Path, **config_kwargs):
    jsonl_path = tmp_path / "traces.jsonl"
    config = OTelConfig(jsonl_path=str(jsonl_path), **config_kwargs)
    setup = setup_tracing(config)
    tracer = OTelTracer(setup.provider, service_name=config.service_name)
    return tracer, setup, jsonl_path


# --- OTelConfig ------------------------------------------------------------


def test_otel_config_defaults():
    config = OTelConfig()
    assert config.service_name == "tiny-llm"
    assert config.exporter == "none"
    assert config.otlp_endpoint == "http://localhost:4317"
    assert config.jsonl_path is None
    assert config.sample_ratio == 1.0
    assert config.batch is False
    assert config.seed == 1337


def test_otel_config_rejects_unknown_exporter():
    with pytest.raises(ValueError):
        OTelConfig(exporter="jaeger")


def test_otel_config_clamps_sample_ratio():
    assert OTelConfig(sample_ratio=2.0).sample_ratio == 1.0
    assert OTelConfig(sample_ratio=-1.0).sample_ratio == 0.0
    assert OTelConfig(sample_ratio=0.25).sample_ratio == 0.25


def test_otel_config_normalizes_empty_jsonl_path():
    assert OTelConfig(jsonl_path="").jsonl_path is None
    assert OTelConfig(jsonl_path="x.jsonl").jsonl_path == "x.jsonl"


# --- JSONLSpanExporter -----------------------------------------------------


def test_jsonl_exporter_writes_one_span_per_line(tmp_path):
    tracer, setup, jsonl_path = _make_tracer(tmp_path)
    trace_id = tracer.start_trace("request", {"user": "u1"})
    span = tracer.start_span(trace_id, "work", {"step": 1})
    tracer.end_span(span, status="ok", attributes={"tokens": 5})
    setup.provider.force_flush()
    lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["name"] == "work"
    assert record["status"] == "ok"
    assert record["attributes"]["step"] == 1
    assert record["attributes"]["tokens"] == 5
    assert record["attributes"]["tiny_llm.trace_id"] == trace_id
    assert record["service_name"] == "tiny-llm"
    assert record["parent_span_id"] is None
    assert len(record["trace_id"]) == 32
    assert len(record["span_id"]) == 16
    assert record["duration_ms"] >= 0.0
    setup.provider.shutdown()


def test_jsonl_exporter_appends_and_counts(tmp_path):
    path = tmp_path / "spans.jsonl"
    exporter = JSONLSpanExporter(path)
    assert exporter.force_flush() is True
    assert exporter.export([]).name == "SUCCESS"
    assert exporter.exported == 0
    assert not path.exists()
    exporter.shutdown()


def test_jsonl_exporter_export_result_and_parent(tmp_path):
    tracer, setup, jsonl_path = _make_tracer(tmp_path)
    trace_id = tracer.start_trace("root")
    root = tracer.start_span(trace_id, "root")
    child = tracer.start_span(trace_id, "child")
    tracer.end_span(child, status="ok")
    tracer.end_span(root, status="ok")
    setup.provider.force_flush()
    records = load_spans_jsonl(jsonl_path)
    assert len(records) == 2
    by_name = {record["name"]: record for record in records}
    assert by_name["root"]["parent_span_id"] is None
    assert by_name["child"]["parent_span_id"] == by_name["root"]["span_id"]
    assert by_name["root"]["trace_id"] == by_name["child"]["trace_id"]
    setup.provider.shutdown()


# --- setup_tracing ---------------------------------------------------------


def test_setup_tracing_none_exporter_has_no_exporters(tmp_path):
    setup = setup_tracing(OTelConfig(jsonl_path=str(tmp_path / "t.jsonl")))
    assert setup.exporters == ["jsonl"]
    setup.provider.shutdown()


def test_setup_tracing_console_exporter(tmp_path, capsys):
    config = OTelConfig(
        exporter="console", jsonl_path=str(tmp_path / "t.jsonl")
    )
    setup = setup_tracing(config)
    assert setup.exporters == ["jsonl", "console"]
    tracer = OTelTracer(setup.provider)
    trace_id = tracer.start_trace("console_trace")
    span = tracer.start_span(trace_id, "console_span")
    tracer.end_span(span, status="ok")
    setup.provider.force_flush()
    captured = capsys.readouterr()
    assert "console_span" in captured.out
    setup.provider.shutdown()


def test_setup_tracing_otlp_uses_configured_endpoint(monkeypatch, tmp_path):
    calls = []
    memory = InMemorySpanExporter()

    def fake_otlp(endpoint):
        calls.append(endpoint)
        return memory

    monkeypatch.setattr(otel_module, "_make_otlp_exporter", fake_otlp)
    config = OTelConfig(
        exporter="otlp",
        otlp_endpoint="http://collector:4317",
        jsonl_path=str(tmp_path / "t.jsonl"),
    )
    setup = setup_tracing(config)
    assert calls == ["http://collector:4317"]
    assert setup.exporters == ["jsonl", "otlp"]
    tracer = OTelTracer(setup.provider)
    trace_id = tracer.start_trace("otlp_trace")
    span = tracer.start_span(trace_id, "otlp_span")
    tracer.end_span(span, status="ok")
    setup.provider.force_flush()
    assert len(memory.get_finished_spans()) == 1
    assert memory.get_finished_spans()[0].name == "otlp_span"
    setup.provider.shutdown()


def test_setup_tracing_batch_processor(tmp_path):
    config = OTelConfig(jsonl_path=str(tmp_path / "t.jsonl"), batch=True)
    setup = setup_tracing(config)
    tracer = OTelTracer(setup.provider)
    trace_id = tracer.start_trace("batch")
    span = tracer.start_span(trace_id, "batch_span")
    tracer.end_span(span, status="ok")
    setup.provider.force_flush()
    assert len(load_spans_jsonl(tmp_path / "t.jsonl")) == 1
    setup.provider.shutdown()


def test_setup_tracing_extra_exporters(tmp_path):
    memory = InMemorySpanExporter()
    setup = setup_tracing(
        OTelConfig(jsonl_path=str(tmp_path / "t.jsonl")),
        extra_exporters=[memory],
    )
    assert setup.exporters == ["jsonl", "InMemorySpanExporter"]
    setup.provider.shutdown()


def test_build_tracer_provider_returns_provider(tmp_path):
    provider = build_tracer_provider(
        OTelConfig(jsonl_path=str(tmp_path / "t.jsonl"))
    )
    assert hasattr(provider, "get_tracer")
    provider.shutdown()


def test_sample_ratio_zero_exports_nothing(tmp_path):
    jsonl_path = tmp_path / "t.jsonl"
    config = OTelConfig(jsonl_path=str(jsonl_path), sample_ratio=0.0)
    setup = setup_tracing(config)
    tracer = OTelTracer(setup.provider)
    trace_id = tracer.start_trace("unsampled")
    span = tracer.start_span(trace_id, "unsampled_span")
    tracer.end_span(span, status="ok")
    setup.provider.force_flush()
    assert not jsonl_path.exists() or jsonl_path.read_text() == ""
    assert len(tracer.traces()) == 1
    setup.provider.shutdown()


# --- OTelTracer ------------------------------------------------------------


def test_otel_tracer_matches_phase8_interface(tmp_path):
    tracer, setup, _ = _make_tracer(tmp_path)
    trace_id = tracer.start_trace("request", {"user": "u1"})
    assert len(trace_id) == 32
    span = tracer.start_span(trace_id, "work", {"step": 1})
    assert span.trace_id == trace_id
    assert span.name == "work"
    tracer.end_span(span, status="ok", attributes={"done": True})
    trace = tracer.get_trace(trace_id)
    assert trace["name"] == "request"
    assert trace["status"] == "ok"
    assert len(trace["spans"]) == 1
    assert trace["spans"][0]["attributes"]["done"] is True
    assert len(tracer.traces()) == 1
    assert tracer.get_trace("missing") is None
    tracer.clear()
    assert tracer.traces() == []
    setup.provider.shutdown()


def test_otel_tracer_status_mapping(tmp_path):
    tracer, setup, jsonl_path = _make_tracer(tmp_path)
    for status in ("ok", "error", "rate_limited", "budget_exceeded"):
        trace_id = tracer.start_trace(f"trace_{status}")
        span = tracer.start_span(trace_id, f"span_{status}")
        tracer.end_span(span, status=status, attributes={"error": "boom"})
    setup.provider.force_flush()
    records = load_spans_jsonl(jsonl_path)
    by_name = {record["name"]: record for record in records}
    assert by_name["span_ok"]["status"] == "ok"
    assert by_name["span_ok"]["otel_status"] == "ok"
    assert by_name["span_error"]["status"] == "error"
    assert by_name["span_error"]["otel_status"] == "error"
    assert by_name["span_rate_limited"]["status"] == "rate_limited"
    assert by_name["span_rate_limited"]["otel_status"] == "unset"
    assert by_name["span_budget_exceeded"]["status"] == "budget_exceeded"
    setup.provider.shutdown()


def test_otel_tracer_sanitizes_attributes(tmp_path):
    tracer, setup, jsonl_path = _make_tracer(tmp_path)
    trace_id = tracer.start_trace("attrs")
    span = tracer.start_span(
        trace_id,
        "attrs_span",
        {
            "none": None,
            "flag": True,
            "count": 3,
            "ratio": 0.5,
            "text": "hi",
            "items": ["a", "b"],
            "mixed": [1, {"k": "v"}],
            "nested": {"a": 1},
        },
    )
    tracer.end_span(span, status="ok")
    setup.provider.force_flush()
    record = load_spans_jsonl(jsonl_path)[0]
    attrs = record["attributes"]
    assert "none" not in attrs
    assert attrs["flag"] is True
    assert attrs["count"] == 3
    assert attrs["ratio"] == 0.5
    assert attrs["text"] == "hi"
    assert attrs["items"] == ["a", "b"]
    assert json.loads(attrs["mixed"]) == [1, {"k": "v"}]
    assert json.loads(attrs["nested"]) == {"a": 1}
    setup.provider.shutdown()


def test_otel_tracer_unknown_trace_creates_root(tmp_path):
    tracer, setup, jsonl_path = _make_tracer(tmp_path)
    span = tracer.start_span("f" * 32, "orphan")
    tracer.end_span(span, status="ok")
    setup.provider.force_flush()
    records = load_spans_jsonl(jsonl_path)
    assert len(records) == 1
    assert records[0]["parent_span_id"] is None
    setup.provider.shutdown()


def test_otel_tracer_end_unknown_span_is_noop(tmp_path):
    tracer, setup, _ = _make_tracer(tmp_path)
    from tiny_llm.observability import Span

    span = Span("t", "s", "plain", start_time=1.0)
    tracer.end_span(span, status="ok")
    assert span.end_time is not None
    setup.provider.shutdown()


def test_otel_tracer_nested_spans_share_trace(tmp_path):
    tracer, setup, jsonl_path = _make_tracer(tmp_path)
    trace_id = tracer.start_trace("root")
    root = tracer.start_span(trace_id, "root")
    child_a = tracer.start_span(trace_id, "child_a")
    child_b = tracer.start_span(trace_id, "child_b")
    tracer.end_span(child_a, status="ok")
    tracer.end_span(child_b, status="ok")
    tracer.end_span(root, status="ok")
    setup.provider.force_flush()
    records = load_spans_jsonl(jsonl_path)
    assert len({record["trace_id"] for record in records}) == 1
    by_name = {record["name"]: record for record in records}
    assert by_name["child_a"]["parent_span_id"] == by_name["root"]["span_id"]
    assert by_name["child_b"]["parent_span_id"] == by_name["root"]["span_id"]
    setup.provider.shutdown()


# --- OTelObservability -----------------------------------------------------


def test_otel_observability_trace_request(tmp_path):
    jsonl_path = tmp_path / "obs.jsonl"
    obs = OTelObservability(
        OTelConfig(jsonl_path=str(jsonl_path), service_name="svc")
    )
    assert obs.exporter_names == ["jsonl"]
    result, trace = obs.trace_request(
        "agent.run",
        lambda: {
            "route": "tiny_model",
            "usage": {
                "tokens_in": 4,
                "tokens_out": 6,
                "cost_usd": 0.00001,
            },
            "flags": ["ok"],
        },
        {"user": "u1"},
    )
    assert result["route"] == "tiny_model"
    assert trace["status"] == "ok"
    assert obs.metrics.snapshot()["requests_total"] == 1
    obs.shutdown()
    records = load_spans_jsonl(jsonl_path)
    assert len(records) == 1
    assert records[0]["name"] == "agent.run"
    assert records[0]["service_name"] == "svc"
    assert records[0]["attributes"]["tokens_out"] == 6


def test_otel_observability_wraps_inner_metrics(tmp_path):
    inner = Observability()
    obs = OTelObservability(
        OTelConfig(jsonl_path=str(tmp_path / "obs.jsonl")), inner=inner
    )
    assert obs.metrics is inner.metrics
    assert obs.tracer.inner is inner.tracer
    obs.shutdown()


def test_otel_observability_with_provider(tmp_path):
    setup = setup_tracing(OTelConfig(jsonl_path=str(tmp_path / "obs.jsonl")))
    obs = OTelObservability(tracer_provider=setup.provider)
    assert obs.exporter_names == []
    obs.shutdown()


# --- span_to_record --------------------------------------------------------


def test_span_to_record_round_trip(tmp_path):
    tracer, setup, jsonl_path = _make_tracer(tmp_path)
    trace_id = tracer.start_trace("t")
    span = tracer.start_span(trace_id, "s", {"a": 1})
    tracer.end_span(span, status="ok")
    setup.provider.force_flush()
    record = load_spans_jsonl(jsonl_path)[0]
    assert set(record) >= {
        "trace_id",
        "span_id",
        "parent_span_id",
        "name",
        "start_time_ns",
        "end_time_ns",
        "duration_ms",
        "attributes",
        "status",
        "otel_status",
        "service_name",
    }
    assert record["end_time_ns"] >= record["start_time_ns"]
    setup.provider.shutdown()


# --- load_spans_jsonl ------------------------------------------------------


def test_load_spans_jsonl_skips_blank_lines(tmp_path):
    path = tmp_path / "spans.jsonl"
    path.write_text(
        json.dumps(_record()) + "\n\n" + json.dumps(_record(span_id="c" * 16)),
        encoding="utf-8",
    )
    spans = load_spans_jsonl(path)
    assert len(spans) == 2


def test_load_spans_jsonl_invalid_json_raises(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_spans_jsonl(path)


def test_load_spans_jsonl_non_object_raises(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a JSON object"):
        load_spans_jsonl(path)


# --- verify_spans ----------------------------------------------------------


def test_verify_spans_valid_single_span():
    result = verify_spans([_record()])
    assert result["ok"] is True
    assert result["spans"] == 1
    assert result["traces"] == 1
    assert result["errors"] == []
    assert all(result["checks"].values())


def test_verify_spans_valid_nested_trace():
    spans = [
        _record(span_id="1" * 16, name="root"),
        _record(
            span_id="2" * 16,
            parent_span_id="1" * 16,
            name="child",
            start_ns=1_000_500_000,
            end_ns=1_001_500_000,
        ),
    ]
    result = verify_spans(spans)
    assert result["ok"] is True
    assert result["traces"] == 1


def test_verify_spans_missing_fields():
    span = _record()
    del span["name"]
    result = verify_spans([span])
    assert result["ok"] is False
    assert result["checks"]["required_fields"] is False
    assert any("missing fields" in error for error in result["errors"])


def test_verify_spans_invalid_ids():
    result = verify_spans([_record(trace_id="xyz", span_id="short")])
    assert result["ok"] is False
    assert result["checks"]["required_fields"] is False


def test_verify_spans_duplicate_span_id():
    spans = [
        _record(span_id="1" * 16, name="a"),
        _record(span_id="1" * 16, name="b"),
    ]
    result = verify_spans(spans)
    assert result["checks"]["unique_span_ids"] is False


def test_verify_spans_end_before_start():
    result = verify_spans([_record(start_ns=2_000_000_000, end_ns=1_000_000_000)])
    assert result["checks"]["timestamps_ordered"] is False


def test_verify_spans_duration_mismatch():
    span = _record()
    span["duration_ms"] = 999.0
    result = verify_spans([span])
    assert result["checks"]["durations_consistent"] is False


def test_verify_spans_missing_parent():
    result = verify_spans([_record(parent_span_id="9" * 16)])
    assert result["checks"]["parents_resolve"] is False
    assert result["checks"]["single_root_per_trace"] is False


def test_verify_spans_multiple_roots():
    spans = [
        _record(span_id="1" * 16, name="a"),
        _record(span_id="2" * 16, name="b"),
    ]
    result = verify_spans(spans)
    assert result["checks"]["single_root_per_trace"] is False


def test_verify_spans_cycle_detected():
    spans = [
        _record(span_id="1" * 16, parent_span_id="2" * 16, name="a"),
        _record(span_id="2" * 16, parent_span_id="1" * 16, name="b"),
    ]
    result = verify_spans(spans)
    assert result["checks"]["no_cycles"] is False


def test_verify_spans_non_dict_entry():
    result = verify_spans(["not a span"])
    assert result["ok"] is False
    assert result["checks"]["required_fields"] is False


def test_verify_spans_bad_attributes_and_status():
    span = _record()
    span["attributes"] = ["not", "a", "dict"]
    span["status"] = ""
    result = verify_spans([span])
    assert result["checks"]["required_fields"] is False


# --- grouping and rendering ------------------------------------------------


def test_group_spans_by_trace_orders_by_start_time():
    spans = [
        _record(span_id="2" * 16, start_ns=2_000_000_000, end_ns=2_001_000_000),
        _record(span_id="1" * 16, start_ns=1_000_000_000, end_ns=1_001_000_000),
        _record(trace_id="b" * 32, span_id="3" * 16),
    ]
    groups = group_spans_by_trace(spans)
    assert set(groups) == {"a" * 32, "b" * 32}
    assert [span["span_id"] for span in groups["a" * 32]] == [
        "1" * 16,
        "2" * 16,
    ]


def test_render_trace_tree_and_attributes():
    spans = [
        _record(span_id="1" * 16, name="root", attributes={"route": "tiny_model"}),
        _record(
            span_id="2" * 16,
            parent_span_id="1" * 16,
            name="child",
            start_ns=1_000_500_000,
            end_ns=1_001_500_000,
            attributes={"tokens_out": 12},
        ),
    ]
    text = render_trace("a" * 32, spans)
    lines = text.splitlines()
    assert lines[0].startswith(f"trace {'a' * 32} (root)")
    assert "spans=2" in lines[0]
    assert "status=ok" in lines[0]
    assert lines[1].startswith("  root ")
    assert "route=tiny_model" in lines[1]
    assert lines[2].startswith("    child ")
    assert "tokens_out=12" in lines[2]


def test_render_trace_error_status_wins():
    spans = [
        _record(span_id="1" * 16, name="root", status="ok"),
        _record(
            span_id="2" * 16,
            parent_span_id="1" * 16,
            name="child",
            status="error",
        ),
    ]
    text = render_trace("a" * 32, spans)
    assert "status=error" in text.splitlines()[0]


def test_render_trace_truncates_long_attributes():
    spans = [
        _record(attributes={"query": "x" * 200}),
    ]
    text = render_trace("a" * 32, spans)
    assert "..." in text
    assert "x" * 200 not in text


def test_render_trace_missing_parent_treated_as_root():
    spans = [_record(parent_span_id="9" * 16, name="orphan")]
    text = render_trace("a" * 32, spans)
    assert "  orphan " in text


def test_render_trace_empty():
    text = render_trace("a" * 32, [])
    assert "spans=0" in text


# --- replay_traces ---------------------------------------------------------


def test_replay_traces_end_to_end(tmp_path):
    tracer, setup, jsonl_path = _make_tracer(tmp_path)
    trace_id = tracer.start_trace("root")
    root = tracer.start_span(trace_id, "root", {"route": "tiny_model"})
    child = tracer.start_span(trace_id, "child", {"tokens_out": 4})
    tracer.end_span(child, status="ok")
    tracer.end_span(root, status="ok")
    setup.provider.force_flush()
    setup.provider.shutdown()
    replay = replay_traces(jsonl_path)
    assert replay["lines"] == 2
    assert replay["spans"] == 2
    assert replay["traces"] == 1
    assert replay["verification"]["ok"] is True
    assert len(replay["rendered"]) == 1
    assert "root" in replay["rendered"][0]
    assert "child" in replay["rendered"][0]
    assert replay["trace_summaries"][0]["name"] == "root"
    assert replay["trace_summaries"][0]["spans"] == 2


def test_replay_traces_empty_file(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    replay = replay_traces(path)
    assert replay["spans"] == 0
    assert replay["traces"] == 0
    assert replay["verification"]["ok"] is True
    assert replay["rendered"] == []


# --- benchmark -------------------------------------------------------------


def test_run_otel_benchmark_schema_and_replay(tmp_path):
    results_path = tmp_path / "otel.json"
    jsonl_path = tmp_path / "traces.jsonl"
    results = run_otel_benchmark(
        num_requests=8,
        users=2,
        seed=7,
        results_path=str(results_path),
        jsonl_path=str(jsonl_path),
    )
    assert results_path.exists()
    assert json.loads(results_path.read_text(encoding="utf-8")) == results
    assert set(results) == {
        "verdict",
        "summary",
        "config",
        "otel",
        "gateway",
        "nested_demo",
        "replay",
        "caveats",
    }
    summary = results["summary"]
    assert summary["gateway_requests"] == 8
    assert summary["gateway_traces"] == 8
    assert summary["gateway_spans"] == 8
    assert summary["traces"] == 9
    assert summary["spans"] == 11
    assert summary["jsonl_lines"] == 11
    assert summary["replay_verified"] is True
    assert summary["replay_errors"] == 0
    assert summary["exporters"] == ["jsonl"]
    assert summary["cache_hit_rate"] == pytest.approx(0.5)
    assert summary["router_accuracy"] == 1.0
    assert results["otel"]["sampler"] == "always_on"
    assert results["replay"]["verification"]["ok"] is True
    assert len(results["replay"]["trace_summaries"]) == 9
    assert results["nested_demo"]["trace_id"]
    assert jsonl_path.exists()
    assert len(load_spans_jsonl(jsonl_path)) == 11


def test_run_otel_benchmark_default_jsonl_is_temporary(tmp_path):
    results = run_otel_benchmark(
        num_requests=4,
        users=1,
        results_path=str(tmp_path / "otel.json"),
    )
    assert results["summary"]["spans"] == 7
    assert results["replay"]["verification"]["ok"] is True
    assert not Path(results["config"]["jsonl_path"]).exists()


def test_run_otel_benchmark_zero_requests(tmp_path):
    results = run_otel_benchmark(
        num_requests=0,
        users=1,
        results_path=str(tmp_path / "zero.json"),
    )
    assert results["summary"]["gateway_requests"] == 0
    assert results["summary"]["traces"] == 1
    assert results["summary"]["spans"] == 3
    assert results["summary"]["replay_verified"] is True


def test_run_otel_benchmark_rejects_invalid_args(tmp_path):
    with pytest.raises(ValueError):
        run_otel_benchmark(users=0, results_path="")
    with pytest.raises(ValueError):
        run_otel_benchmark(num_requests=-1, results_path="")
    with pytest.raises(ValueError):
        run_otel_benchmark(exporter="bad", results_path="")


def test_run_otel_benchmark_without_results_path(tmp_path):
    results = run_otel_benchmark(
        num_requests=4,
        users=1,
        results_path="",
        jsonl_path=str(tmp_path / "t.jsonl"),
    )
    assert results["summary"]["replay_verified"] is True


def test_run_otel_benchmark_counts_are_deterministic(tmp_path):
    first = run_otel_benchmark(
        num_requests=8,
        users=2,
        seed=7,
        results_path="",
        jsonl_path=str(tmp_path / "first.jsonl"),
    )
    second = run_otel_benchmark(
        num_requests=8,
        users=2,
        seed=7,
        results_path="",
        jsonl_path=str(tmp_path / "second.jsonl"),
    )
    for key in (
        "traces",
        "spans",
        "jsonl_lines",
        "gateway_requests",
        "gateway_traces",
        "gateway_spans",
        "cache_hit_rate",
        "rate_limited",
        "fallbacks",
        "router_accuracy",
    ):
        assert first["summary"][key] == second["summary"][key]
    assert first["gateway"]["cache"] == second["gateway"]["cache"]
    assert first["gateway"]["rate_limit"] == second["gateway"]["rate_limit"]
    assert first["gateway"]["budget"] == second["gateway"]["budget"]
    assert first["gateway"]["router"]["routes"] == second["gateway"]["router"]["routes"]


# --- CLI -------------------------------------------------------------------


def test_build_parser_defaults():
    args = build_parser().parse_args([])
    assert args.num_requests == 40
    assert args.users == 4
    assert args.seed == 1337
    assert args.exporter == "none"
    assert args.otlp_endpoint == "http://localhost:4317"
    assert args.jsonl == ""
    assert args.sample_ratio == 1.0
    assert args.results == "reports/phase9_otel_results.json"


def test_build_parser_custom_args():
    args = build_parser().parse_args(
        [
            "--num-requests",
            "12",
            "--users",
            "3",
            "--seed",
            "9",
            "--exporter",
            "console",
            "--otlp-endpoint",
            "http://x:4317",
            "--jsonl",
            "out.jsonl",
            "--sample-ratio",
            "0.5",
            "--results",
            "out.json",
        ]
    )
    assert args.num_requests == 12
    assert args.users == 3
    assert args.seed == 9
    assert args.exporter == "console"
    assert args.otlp_endpoint == "http://x:4317"
    assert args.jsonl == "out.jsonl"
    assert args.sample_ratio == 0.5
    assert args.results == "out.json"


def test_main_writes_results_and_prints_summary(tmp_path, capsys):
    results_path = tmp_path / "otel.json"
    jsonl_path = tmp_path / "traces.jsonl"
    code = main(
        [
            "--num-requests",
            "4",
            "--users",
            "1",
            "--jsonl",
            str(jsonl_path),
            "--results",
            str(results_path),
        ]
    )
    assert code == 0
    output = capsys.readouterr().out
    assert str(results_path) in output
    assert "replay_verified=True" in output
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["summary"]["gateway_requests"] == 4
    assert payload["summary"]["replay_verified"] is True


def test_main_invalid_exporter_exits(tmp_path):
    with pytest.raises(SystemExit):
        main(["--exporter", "bad", "--results", str(tmp_path / "x.json")])


def test_main_invalid_users_exits(tmp_path):
    with pytest.raises(SystemExit):
        main(["--users", "0", "--results", str(tmp_path / "x.json")])
