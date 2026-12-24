"""Render the Phase 8 production AI engineering report and charts.

The report reads the six JSON files produced by the Phase 8 modules
(``tiny_llm.paged_kv``, ``tiny_llm.llm_judge``, ``tiny_llm.golden_set``,
``tiny_llm.rag_eval``, ``tiny_llm.multi_agent``, and ``tiny_llm.gateway``)
and renders a markdown summary covering serving, evals, RAG, agents, and
the gateway, plus five matplotlib charts.

Missing or malformed result files render "not run" placeholders instead of
failing, and charts whose data is missing are skipped.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

RESULTS_FILES = {
    "serving": "phase8_serving_results.json",
    "judge": "phase8_judge_results.json",
    "golden": "phase8_golden_results.json",
    "rag": "phase8_rag_results.json",
    "agents": "phase8_agents_results.json",
    "gateway": "phase8_gateway_results.json",
}
DEFAULT_OUT = "reports/phase8.md"
DEFAULT_CHART_DIR = "reports"
PRODUCER = (
    "python -m tiny_llm.paged_kv / llm_judge / golden_set / "
    "rag_eval / multi_agent / gateway"
)
CHART_FILES = {
    "serving": "phase8_serving.png",
    "judge": "phase8_judge.png",
    "rag": "phase8_rag.png",
    "agents": "phase8_agents.png",
    "gateway": "phase8_gateway.png",
}

ENGINE_ORDER = (
    "baseline_contiguous",
    "paged",
    "paged_prefix_cache",
    "paged_chunked_prefill",
)
METHOD_ORDER = ("bm25", "dense", "hybrid_rrf", "hybrid_rerank")
ROUTE_ORDER = ("tiny_model", "llm", "cache")


def _dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def _num(value) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fmt_num(value, digits: int = 2) -> str:
    num = _num(value)
    if num is None:
        return "—"
    return f"{num:.{digits}f}"


def _fmt_int(value) -> str:
    num = _num(value)
    if num is None:
        return "—"
    return f"{int(round(num)):,}"


def _fmt_pct(value, digits: int = 1) -> str:
    num = _num(value)
    if num is None:
        return "—"
    if num <= 1.0:
        num *= 100.0
    return f"{num:.{digits}f}%"


def _fmt_bool(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "yes", "ok", "pass", "passed"):
            return "yes"
        if lowered in ("false", "no", "fail", "failed"):
            return "no"
    return "yes" if value else "no"


def _fmt_bytes(value) -> str:
    num = _num(value)
    if num is None:
        return "—"
    units = ("B", "KB", "MB", "GB", "TB")
    size = float(num)
    index = 0
    while size >= 1024.0 and index < len(units) - 1:
        size /= 1024.0
        index += 1
    if index == 0:
        return f"{int(round(size))} B"
    return f"{size:.1f} {units[index]}"


def _fmt_pair(first, second, digits: int = 1) -> str:
    return f"{_fmt_num(first, digits)} / {_fmt_num(second, digits)}"


def _fmt_ci(low, high, digits: int = 2) -> str:
    low_text = _fmt_num(low, digits)
    high_text = _fmt_num(high, digits)
    if low_text == "—" and high_text == "—":
        return "—"
    return f"{low_text} – {high_text}"


def _count_value(value) -> str:
    if isinstance(value, list):
        return _fmt_int(len(value))
    return _fmt_int(value)


def _truncate(text, limit: int) -> str:
    if text is None:
        return ""
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    if limit <= 1:
        return "…"[:limit]
    return text[: limit - 1].rstrip() + "…"


def _md_cell(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    text = " ".join(str(value).split())
    if not text:
        return "—"
    return text.replace("|", "\\|")


def _relative_chart_link(chart_path: Path, out_path: Path) -> str:
    try:
        rel = os.path.relpath(chart_path.resolve(), out_path.parent.resolve())
    except ValueError:
        rel = chart_path.name
    return Path(rel).as_posix()


def _ordered_engines(engines: dict) -> list[str]:
    names = [name for name in ENGINE_ORDER if name in engines]
    names.extend(name for name in engines if name not in names)
    return names


def _ordered_methods(retrieval: dict) -> list[str]:
    names = [name for name in METHOD_ORDER if name in retrieval]
    names.extend(name for name in retrieval if name not in names)
    return names


def _cases(golden: dict | None) -> list[dict]:
    if not isinstance(golden, dict):
        return []
    raw = golden.get("cases")
    if not isinstance(raw, list):
        return []
    return [case for case in raw if isinstance(case, dict)]


def _case_id(item) -> str | None:
    if isinstance(item, dict):
        value = item.get("case_id") or item.get("id") or item.get("case")
        return str(value) if value is not None else None
    if item is None:
        return None
    return str(item)


def _regression_count(summary: dict, baseline: dict) -> int | None:
    raw = summary.get("regressions")
    if raw is None:
        raw = baseline.get("regressions")
    if isinstance(raw, list):
        return len(raw)
    num = _num(raw)
    return int(num) if num is not None else None


def _regression_ids(summary: dict, baseline: dict) -> list[str]:
    raw = summary.get("regressions")
    if raw is None:
        raw = baseline.get("regressions")
    if not isinstance(raw, list):
        return []
    ids: list[str] = []
    for item in raw:
        case_id = _case_id(item)
        if case_id:
            ids.append(case_id)
    return ids


def _golden_categories(golden: dict | None) -> dict[str, dict]:
    if not isinstance(golden, dict):
        return {}
    summary = _dict(golden.get("summary"))
    raw = summary.get("by_category")
    out: dict[str, dict] = {}
    if isinstance(raw, dict):
        for name, value in raw.items():
            if isinstance(value, dict):
                total = _num(value.get("total"))
                passed = _num(value.get("passed"))
                rate = _num(value.get("pass_rate"))
                if rate is None and total and passed is not None and total > 0:
                    rate = passed / total
                if rate is not None and rate > 1.0:
                    rate /= 100.0
                out[str(name)] = {
                    "total": int(total) if total is not None else None,
                    "passed": int(passed) if passed is not None else None,
                    "pass_rate": rate,
                }
            else:
                rate = _num(value)
                if rate is not None and rate > 1.0:
                    rate /= 100.0
                out[str(name)] = {
                    "total": None,
                    "passed": None,
                    "pass_rate": rate,
                }
    if out:
        return out
    for case in _cases(golden):
        category = str(case.get("category") or "uncategorized")
        row = out.setdefault(
            category, {"total": 0, "passed": 0, "pass_rate": None}
        )
        row["total"] += 1
        if case.get("passed"):
            row["passed"] += 1
    for row in out.values():
        if row["total"]:
            row["pass_rate"] = row["passed"] / row["total"]
    return out


def _best_engine(engines: dict) -> tuple[str | None, float | None]:
    best_name = None
    best_tps = None
    for name in _ordered_engines(engines):
        tps = _num(_dict(engines.get(name)).get("throughput_tok_s"))
        if tps is None:
            continue
        if best_tps is None or tps > best_tps:
            best_name, best_tps = name, tps
    return best_name, best_tps


def _best_retriever(
    retrieval: dict,
) -> tuple[str | None, float | None, float | None]:
    best_name = None
    best_recall = None
    best_mrr = None
    for name in _ordered_methods(retrieval):
        row = _dict(retrieval.get(name))
        recall = _num(row.get("recall_at_k"))
        mrr = _num(row.get("mrr"))
        if recall is None:
            continue
        if best_recall is None or recall > best_recall:
            best_name, best_recall, best_mrr = name, recall, mrr
    return best_name, best_recall, best_mrr


def _router_routes(router: dict) -> dict[str, float]:
    routes = _dict(router.get("routes"))
    out: dict[str, float] = {}
    for key, value in routes.items():
        num = _num(value)
        if num is not None:
            out[str(key)] = num
    if out:
        return out
    decisions = router.get("decisions")
    if isinstance(decisions, list):
        for decision in decisions:
            if not isinstance(decision, dict):
                continue
            route = (
                decision.get("route")
                or decision.get("chosen")
                or decision.get("selected")
            )
            if route is None:
                continue
            out[str(route)] = out.get(str(route), 0.0) + 1.0
    return out


def _router_accuracy(gateway: dict) -> float | None:
    summary = _dict(gateway.get("summary"))
    accuracy = _num(summary.get("router_accuracy"))
    if accuracy is not None:
        return accuracy
    router = _dict(gateway.get("router"))
    decisions = router.get("decisions")
    if not isinstance(decisions, list) or not decisions:
        return None
    flags: list[bool] = []
    for decision in decisions:
        if not isinstance(decision, dict):
            continue
        if "correct" in decision:
            flags.append(bool(decision.get("correct")))
        elif "expected" in decision:
            chosen = decision.get("chosen", decision.get("route"))
            if chosen is not None:
                flags.append(decision.get("expected") == chosen)
    if not flags:
        return None
    return sum(1 for flag in flags if flag) / len(flags)


def _trace_summary(trace) -> str:
    if not isinstance(trace, list) or not trace:
        return "—"
    counts: dict[str, int] = {}
    for step in trace:
        if not isinstance(step, dict):
            continue
        role = str(step.get("role") or "unknown")
        counts[role] = counts.get(role, 0) + 1
    if not counts:
        return f"{len(trace)} steps"
    detail = ", ".join(f"{role} {count}" for role, count in counts.items())
    return f"{len(trace)} steps: {detail}"


def _human_labels_text(raw) -> str:
    if not isinstance(raw, dict) or not raw:
        return "—"
    rows = _num(raw.get("rows"))
    labeled = _num(raw.get("labeled_rows"))
    if rows is None and labeled is None:
        base = "—"
    else:
        base = f"{_fmt_int(labeled)}/{_fmt_int(rows)} labeled"
    agreement = raw.get("agreement")
    if isinstance(agreement, dict) and agreement:
        parts: list[str] = []
        if _num(agreement.get("pearson_r")) is not None:
            parts.append(
                f"Pearson r {_fmt_num(agreement.get('pearson_r'), 2)}"
            )
        if _num(agreement.get("spearman_rho")) is not None:
            parts.append(
                f"Spearman rho {_fmt_num(agreement.get('spearman_rho'), 2)}"
            )
        if _num(agreement.get("within_one_rate")) is not None:
            parts.append(
                f"within-one {_fmt_pct(agreement.get('within_one_rate'))}"
            )
        if _num(agreement.get("n")) is not None:
            parts.append(f"n={_fmt_int(agreement.get('n'))}")
        if parts:
            return f"{base}; agreement: " + ", ".join(parts)
    return f"{base}; agreement: not yet available"


def _verdict_serving(serving: dict | None) -> str:
    if serving is None:
        return "Serving: not run."
    if not serving:
        return "Serving: no data recorded."
    summary = _dict(serving.get("summary"))
    engines = _dict(serving.get("engines"))
    prefix = _dict(serving.get("prefix_cache"))
    best_engine = summary.get("best_throughput_engine")
    best_tps = _num(summary.get("best_throughput_tok_s"))
    if best_tps is None or not best_engine:
        computed_engine, computed_tps = _best_engine(engines)
        if not best_engine:
            best_engine = computed_engine
        if best_tps is None:
            best_tps = computed_tps
    speedup = _num(summary.get("speedup_vs_baseline"))
    if speedup is None:
        baseline_tps = _num(
            _dict(engines.get("baseline_contiguous")).get("throughput_tok_s")
        )
        if baseline_tps and best_tps is not None and baseline_tps > 0:
            speedup = best_tps / baseline_tps
    hit_rate = _num(summary.get("prefix_cache_hit_rate"))
    if hit_rate is None:
        hit_rate = _num(prefix.get("hit_rate"))
    pieces: list[str] = []
    if best_engine and best_tps is not None:
        text = f"{best_engine} reaches {_fmt_num(best_tps, 1)} tok/s"
        if speedup is not None:
            text += f" ({_fmt_num(speedup, 2)}x baseline contiguous)"
        pieces.append(text)
    elif best_engine:
        pieces.append(f"best engine {best_engine}")
    if hit_rate is not None:
        pieces.append(f"prefix cache hit rate {_fmt_pct(hit_rate)}")
    if not pieces:
        return "Serving: no summary metrics recorded."
    return "Serving: " + ", ".join(pieces) + "."


def _verdict_judge(judge: dict | None) -> str:
    if judge is None:
        return "Evals: not run."
    if not judge:
        return "Evals: no data recorded."
    info = _dict(judge.get("judge"))
    rubric = _dict(judge.get("rubric"))
    agreement = _dict(judge.get("agreement"))
    backend = info.get("backend")
    model = info.get("model_id")
    mean = _num(info.get("mean_score"))
    rubric_mean = _num(rubric.get("mean_score"))
    pearson = _num(agreement.get("pearson_r"))
    within_one = _num(agreement.get("within_one_rate"))
    pieces: list[str] = []
    if backend or model:
        label = str(backend or "judge")
        if model:
            label += f" ({model})"
        pieces.append(f"local judge {label}")
    if mean is not None:
        text = f"mean {_fmt_num(mean, 2)}/5"
        if rubric_mean is not None:
            text += f" vs rubric {_fmt_num(rubric_mean, 2)}/5"
        pieces.append(text)
    elif rubric_mean is not None:
        pieces.append(f"rubric mean {_fmt_num(rubric_mean, 2)}/5")
    if pearson is not None:
        pieces.append(f"Pearson r {_fmt_num(pearson, 2)}")
    if within_one is not None:
        pieces.append(f"within-one agreement {_fmt_pct(within_one)}")
    if not pieces:
        return "Evals: no judge metrics recorded."
    return "Evals: " + ", ".join(pieces) + "."


def _verdict_golden(golden: dict | None) -> str:
    if golden is None:
        return "Golden set: not run."
    if not golden:
        return "Golden set: no data recorded."
    summary = _dict(golden.get("summary"))
    baseline = _dict(golden.get("baseline"))
    cases = _cases(golden)
    total = _num(summary.get("total"))
    passed = _num(summary.get("passed"))
    if total is None and cases:
        total = float(len(cases))
    if passed is None and cases:
        passed = float(sum(1 for case in cases if case.get("passed")))
    pass_rate = _num(summary.get("pass_rate"))
    if pass_rate is None and total and passed is not None and total > 0:
        pass_rate = passed / total
    regressions = _regression_count(summary, baseline)
    gate = summary.get("regression_gate_passed")
    if gate is None:
        gate = baseline.get("regression_gate_passed")
    pieces: list[str] = []
    if total is not None and passed is not None:
        text = f"{_fmt_int(passed)}/{_fmt_int(total)} passed"
        if pass_rate is not None:
            text += f" ({_fmt_pct(pass_rate)})"
        pieces.append(text)
    elif pass_rate is not None:
        pieces.append(f"pass rate {_fmt_pct(pass_rate)}")
    if regressions is not None:
        suffix = "" if regressions == 1 else "s"
        pieces.append(f"{regressions} regression{suffix}")
    if gate is not None:
        pieces.append(f"regression gate {'passed' if gate else 'failed'}")
    if not pieces:
        return "Golden set: no summary metrics recorded."
    return "Golden set: " + ", ".join(pieces) + "."


def _verdict_rag(rag: dict | None) -> str:
    if rag is None:
        return "RAG: not run."
    if not rag:
        return "RAG: no data recorded."
    summary = _dict(rag.get("summary"))
    retrieval = _dict(rag.get("retrieval"))
    ragas = _dict(rag.get("ragas_style"))
    best = summary.get("best_retriever")
    recall = _num(summary.get("best_recall_at_k"))
    mrr = _num(summary.get("best_mrr"))
    if best is None or recall is None:
        computed_best, computed_recall, computed_mrr = _best_retriever(
            retrieval
        )
        if best is None:
            best = computed_best
        if recall is None:
            recall = computed_recall
        if mrr is None:
            mrr = computed_mrr
    faithfulness = _num(summary.get("faithfulness"))
    if faithfulness is None:
        faithfulness = _num(ragas.get("faithfulness"))
    pieces: list[str] = []
    if best:
        text = f"best retriever {best}"
        details: list[str] = []
        if recall is not None:
            details.append(f"Recall@k {_fmt_num(recall, 2)}")
        if mrr is not None:
            details.append(f"MRR {_fmt_num(mrr, 2)}")
        if details:
            text += " (" + ", ".join(details) + ")"
        pieces.append(text)
    if faithfulness is not None:
        pieces.append(f"faithfulness {_fmt_num(faithfulness, 2)}")
    if not pieces:
        return "RAG: no summary metrics recorded."
    return "RAG: " + ", ".join(pieces) + "."


def _verdict_agents(agents: dict | None) -> str:
    if agents is None:
        return "Agents: not run."
    if not agents:
        return "Agents: no data recorded."
    summary = _dict(agents.get("summary"))
    mcp = _dict(agents.get("mcp"))
    memory = _dict(agents.get("memory"))
    multi = _dict(agents.get("multi_agent"))
    roundtrip = summary.get("mcp_roundtrip_ok")
    if roundtrip is None:
        roundtrip = mcp.get("roundtrip_ok")
    recall = _num(summary.get("memory_recall_hit_rate"))
    if recall is None:
        recall = _num(memory.get("recall_hit_rate"))
    turns = _num(summary.get("multi_agent_turns"))
    if turns is None:
        turns = _num(multi.get("turns"))
    tool_calls = _num(summary.get("multi_agent_tool_calls"))
    if tool_calls is None:
        tool_calls = _num(multi.get("tool_calls"))
    completed = summary.get("multi_agent_completed")
    pieces: list[str] = []
    if roundtrip is not None:
        pieces.append(f"MCP roundtrip {'ok' if roundtrip else 'failed'}")
    if recall is not None:
        pieces.append(f"memory recall hit rate {_fmt_pct(recall)}")
    if turns is not None:
        if completed is True:
            text = f"multi-agent completed in {_fmt_int(turns)} turns"
        elif completed is False:
            text = (
                f"multi-agent did not complete in {_fmt_int(turns)} turns"
            )
        else:
            text = f"multi-agent ran {_fmt_int(turns)} turns"
        if tool_calls is not None:
            text += f" with {_fmt_int(tool_calls)} tool calls"
        pieces.append(text)
    elif completed is not None:
        pieces.append(
            f"multi-agent {'completed' if completed else 'did not complete'}"
        )
    if not pieces:
        return "Agents: no summary metrics recorded."
    return "Agents: " + ", ".join(pieces) + "."


def _verdict_gateway(gateway: dict | None) -> str:
    if gateway is None:
        return "Gateway: not run."
    if not gateway:
        return "Gateway: no data recorded."
    summary = _dict(gateway.get("summary"))
    cache = _dict(gateway.get("cache"))
    rate_limit = _dict(gateway.get("rate_limit"))
    fallback = _dict(gateway.get("fallback"))
    observability = _dict(gateway.get("observability"))
    latency = _dict(observability.get("latency_ms"))
    hit_rate = _num(summary.get("cache_hit_rate"))
    if hit_rate is None:
        hit_rate = _num(cache.get("hit_rate"))
    rate_limited = _num(summary.get("rate_limited"))
    if rate_limited is None:
        rate_limited = _num(rate_limit.get("rejected"))
    fallbacks = _num(summary.get("fallbacks"))
    if fallbacks is None:
        fallbacks = _num(fallback.get("fallback_calls"))
    accuracy = _num(summary.get("router_accuracy"))
    if accuracy is None:
        accuracy = _router_accuracy(gateway)
    p95 = _num(summary.get("p95_latency_ms"))
    if p95 is None:
        p95 = _num(latency.get("p95"))
    pieces: list[str] = []
    if hit_rate is not None:
        pieces.append(f"cache hit rate {_fmt_pct(hit_rate)}")
    if rate_limited is not None:
        pieces.append(f"{_fmt_int(rate_limited)} rate-limited requests")
    if fallbacks is not None:
        pieces.append(f"{_fmt_int(fallbacks)} fallbacks")
    if accuracy is not None:
        pieces.append(f"router accuracy {_fmt_pct(accuracy)}")
    if p95 is not None:
        pieces.append(f"p95 latency {_fmt_num(p95, 1)} ms")
    if not pieces:
        return "Gateway: no summary metrics recorded."
    return "Gateway: " + ", ".join(pieces) + "."


def _verdict(loaded: dict[str, dict | None]) -> str:
    parts = [
        _verdict_serving(loaded.get("serving")),
        _verdict_judge(loaded.get("judge")),
        _verdict_golden(loaded.get("golden")),
        _verdict_rag(loaded.get("rag")),
        _verdict_agents(loaded.get("agents")),
        _verdict_gateway(loaded.get("gateway")),
    ]
    return "**Verdict:** " + " ".join(parts)


def _serving_section(serving: dict | None, chart_link: str | None) -> str:
    lines = [
        "## Serving: paged KV, prefix caching, chunked prefill",
        "",
    ]
    if serving is None:
        lines.append(
            "_Serving results not run: missing "
            "`phase8_serving_results.json` (generate it with "
            "`python -m tiny_llm.paged_kv`)._"
        )
        return "\n".join(lines)
    if not serving:
        lines.append("_No serving results recorded._")
        return "\n".join(lines)
    engines = _dict(serving.get("engines"))
    prefix = _dict(serving.get("prefix_cache"))
    chunked = _dict(serving.get("chunked_prefill"))
    summary = _dict(serving.get("summary"))

    lines.append("### Engines")
    lines.append("")
    if engines:
        lines.append(
            "| Engine | Throughput tok/s | TTFT p50/p95 ms | "
            "Latency p50/p95 ms | KV memory | Outputs match |"
        )
        lines.append("|---|---:|---:|---:|---:|---|")
        for name in _ordered_engines(engines):
            engine = _dict(engines.get(name))
            lines.append(
                f"| {_md_cell(name)} | "
                f"{_fmt_num(engine.get('throughput_tok_s'), 1)} | "
                f"{_fmt_pair(engine.get('ttft_ms_p50'), engine.get('ttft_ms_p95'), 1)} | "
                f"{_fmt_pair(engine.get('latency_ms_p50'), engine.get('latency_ms_p95'), 1)} | "
                f"{_fmt_bytes(engine.get('kv_memory_bytes'))} | "
                f"{_fmt_bool(engine.get('outputs_match'))} |"
            )
    else:
        lines.append("_No engine results recorded._")
    notes = summary.get("notes")
    if notes:
        lines.append("")
        lines.append(f"**Notes:** {_md_cell(notes)}")
    lines.append("")
    lines.append("### Prefix cache")
    lines.append("")
    if prefix:
        lines.append("| Metric | Value |")
        lines.append("|---|---:|")
        lines.append(f"| Hit rate | {_fmt_pct(prefix.get('hit_rate'))} |")
        lines.append(f"| Hits | {_fmt_int(prefix.get('hits'))} |")
        lines.append(f"| Misses | {_fmt_int(prefix.get('misses'))} |")
        lines.append(
            f"| Saved prefill tokens | "
            f"{_fmt_int(prefix.get('saved_prefill_tokens'))} |"
        )
    else:
        lines.append("_No prefix cache results recorded._")
    lines.append("")
    lines.append("### Chunked prefill")
    lines.append("")
    if chunked:
        lines.append("| Metric | Value |")
        lines.append("|---|---:|")
        lines.append(f"| Chunk size | {_fmt_int(chunked.get('chunk_size'))} |")
        lines.append(f"| Chunks | {_fmt_int(chunked.get('chunks'))} |")
        lines.append(
            f"| TTFT p50 (ms) | {_fmt_num(chunked.get('ttft_ms_p50'), 1)} |"
        )
        lines.append(
            f"| Throughput (tok/s) | "
            f"{_fmt_num(chunked.get('throughput_tok_s'), 1)} |"
        )
    else:
        lines.append("_No chunked prefill results recorded._")
    if chart_link:
        lines.append("")
        lines.append(
            f"![Serving throughput and TTFT by engine]({chart_link})"
        )
    return "\n".join(lines)


def _judge_table(judge: dict) -> list[str]:
    info = _dict(judge.get("judge"))
    rubric = _dict(judge.get("rubric"))
    agreement = _dict(judge.get("agreement"))
    consistency = _dict(judge.get("self_consistency"))
    human = judge.get("human_labels")
    lines = ["| Metric | Value |", "|---|---|"]
    lines.append(f"| Backend | {_md_cell(info.get('backend'))} |")
    lines.append(f"| Model | {_md_cell(info.get('model_id'))} |")
    if _num(info.get("n")) is not None:
        lines.append(f"| Judge samples (n) | {_fmt_int(info.get('n'))} |")
    lines.append(
        f"| Judge mean score | {_fmt_num(info.get('mean_score'), 2)} |"
    )
    lines.append(f"| Judge std | {_fmt_num(info.get('std'), 2)} |")
    lines.append(
        f"| Judge 95% CI | "
        f"{_fmt_ci(info.get('ci_low'), info.get('ci_high'), 2)} |"
    )
    lines.append(
        f"| Rubric mean score | {_fmt_num(rubric.get('mean_score'), 2)} |"
    )
    lines.append(
        f"| Rubric 95% CI | "
        f"{_fmt_ci(rubric.get('ci_low'), rubric.get('ci_high'), 2)} |"
    )
    if _num(rubric.get("n")) is not None:
        lines.append(f"| Rubric samples (n) | {_fmt_int(rubric.get('n'))} |")
    lines.append(
        f"| Agreement Pearson r | {_fmt_num(agreement.get('pearson_r'), 2)} |"
    )
    lines.append(
        f"| Agreement Spearman rho | "
        f"{_fmt_num(agreement.get('spearman_rho'), 2)} |"
    )
    lines.append(
        f"| Agreement mean abs diff | "
        f"{_fmt_num(agreement.get('mean_abs_diff'), 2)} |"
    )
    lines.append(
        f"| Agreement within-one rate | "
        f"{_fmt_pct(agreement.get('within_one_rate'))} |"
    )
    lines.append(
        f"| Self-consistency mean abs diff | "
        f"{_fmt_num(consistency.get('mean_abs_diff'), 2)} |"
    )
    lines.append(
        f"| Self-consistency within-one rate | "
        f"{_fmt_pct(consistency.get('within_one_rate'))} |"
    )
    lines.append(f"| Human labels | {_human_labels_text(human)} |")
    dimensions = _dict(info.get("dimension_means"))
    for name, value in dimensions.items():
        lines.append(
            f"| Dimension: {_md_cell(name)} | {_fmt_num(value, 2)} |"
        )
    return lines


def _golden_tables(golden: dict) -> list[str]:
    summary = _dict(golden.get("summary"))
    baseline = _dict(golden.get("baseline"))
    cases = _cases(golden)
    total = _num(summary.get("total"))
    passed = _num(summary.get("passed"))
    failed = _num(summary.get("failed"))
    if total is None and cases:
        total = float(len(cases))
    if passed is None and cases:
        passed = float(sum(1 for case in cases if case.get("passed")))
    if failed is None and total is not None and passed is not None:
        failed = max(total - passed, 0.0)
    pass_rate = _num(summary.get("pass_rate"))
    if pass_rate is None and total and passed is not None and total > 0:
        pass_rate = passed / total
    regressions = _regression_count(summary, baseline)
    regression_ids = _regression_ids(summary, baseline)
    gate = summary.get("regression_gate_passed")
    if gate is None:
        gate = baseline.get("regression_gate_passed")
    lines = ["| Metric | Value |", "|---|---:|"]
    lines.append(f"| Total cases | {_fmt_int(total)} |")
    lines.append(f"| Passed | {_fmt_int(passed)} |")
    lines.append(f"| Failed | {_fmt_int(failed)} |")
    lines.append(f"| Pass rate | {_fmt_pct(pass_rate)} |")
    lines.append(f"| Regressions | {_fmt_int(regressions)} |")
    lines.append(f"| Regression gate passed | {_fmt_bool(gate)} |")
    baseline_rate = _num(baseline.get("pass_rate"))
    if baseline_rate is not None:
        lines.append(f"| Baseline pass rate | {_fmt_pct(baseline_rate)} |")
    if baseline.get("path"):
        lines.append(f"| Baseline path | {_md_cell(baseline.get('path'))} |")
    if regression_ids:
        lines.append("")
        lines.append(
            "Regressions: "
            + ", ".join(f"`{_md_cell(case_id)}`" for case_id in regression_ids)
        )
    new_passes = summary.get("new_passes")
    if isinstance(new_passes, list) and new_passes:
        ids = [case_id for case_id in map(_case_id, new_passes) if case_id]
        if ids:
            lines.append("")
            lines.append(
                "New passes: "
                + ", ".join(f"`{_md_cell(case_id)}`" for case_id in ids)
            )
    lines.append("")
    lines.append("#### Golden-set pass rate by category")
    lines.append("")
    categories = _golden_categories(golden)
    if categories:
        lines.append("| Category | Total | Passed | Pass rate |")
        lines.append("|---|---:|---:|---:|")
        for name, row in categories.items():
            lines.append(
                f"| {_md_cell(name)} | {_fmt_int(row.get('total'))} | "
                f"{_fmt_int(row.get('passed'))} | "
                f"{_fmt_pct(row.get('pass_rate'))} |"
            )
    else:
        lines.append("_No per-category breakdown recorded._")
    lines.append("")
    lines.append("#### Golden-set cases")
    lines.append("")
    if cases:
        lines.append("| Case | Category | Check | Passed | Detail |")
        lines.append("|---|---|---|---|---|")
        for case in cases:
            lines.append(
                f"| {_md_cell(case.get('case_id'))} | "
                f"{_md_cell(case.get('category'))} | "
                f"{_md_cell(case.get('check'))} | "
                f"{_fmt_bool(case.get('passed'))} | "
                f"{_md_cell(_truncate(case.get('detail'), 80))} |"
            )
    else:
        lines.append("_No golden-set cases recorded._")
    return lines


def _evals_section(
    judge: dict | None, golden: dict | None, chart_link: str | None
) -> str:
    lines = [
        "## Evals: local LLM judge and golden-set regression",
        "",
        "### Local LLM judge",
        "",
    ]
    if judge is None:
        lines.append(
            "_Judge results not run: missing `phase8_judge_results.json` "
            "(generate it with `python -m tiny_llm.llm_judge`)._"
        )
    elif not judge:
        lines.append("_No judge results recorded._")
    else:
        lines.extend(_judge_table(judge))
    lines.append("")
    lines.append("### Golden set")
    lines.append("")
    if golden is None:
        lines.append(
            "_Golden-set results not run: missing "
            "`phase8_golden_results.json` (generate it with "
            "`python -m tiny_llm.golden_set`)._"
        )
    elif not golden:
        lines.append("_No golden-set results recorded._")
    else:
        lines.extend(_golden_tables(golden))
    if chart_link:
        lines.append("")
        lines.append(
            "![Judge vs rubric scores and golden-set pass rate by category]"
            f"({chart_link})"
        )
    return "\n".join(lines)


def _rag_section(rag: dict | None, chart_link: str | None) -> str:
    lines = [
        "## RAG: embeddings, vector store, hybrid search, rerank, "
        "RAGAS-style metrics",
        "",
    ]
    if rag is None:
        lines.append(
            "_RAG results not run: missing `phase8_rag_results.json` "
            "(generate it with `python -m tiny_llm.rag_eval`)._"
        )
        return "\n".join(lines)
    if not rag:
        lines.append("_No RAG results recorded._")
        return "\n".join(lines)
    retrieval = _dict(rag.get("retrieval"))
    latency = _dict(rag.get("latency_ms"))
    ragas = _dict(rag.get("ragas_style"))
    lines.append("### Retrieval quality")
    lines.append("")
    if retrieval:
        lines.append("| Method | Recall@k | MRR | nDCG@k | Latency ms |")
        lines.append("|---|---:|---:|---:|---:|")
        for method in _ordered_methods(retrieval):
            row = _dict(retrieval.get(method))
            lines.append(
                f"| {_md_cell(method)} | "
                f"{_fmt_num(row.get('recall_at_k'), 3)} | "
                f"{_fmt_num(row.get('mrr'), 3)} | "
                f"{_fmt_num(row.get('ndcg_at_k'), 3)} | "
                f"{_fmt_num(latency.get(method), 1)} |"
            )
    else:
        lines.append("_No retrieval results recorded._")
    lines.append("")
    lines.append("### RAGAS-style metrics")
    lines.append("")
    if ragas:
        lines.append("| Metric | Score |")
        lines.append("|---|---:|")
        lines.append(
            f"| Faithfulness | {_fmt_num(ragas.get('faithfulness'), 3)} |"
        )
        lines.append(
            f"| Answer relevancy | "
            f"{_fmt_num(ragas.get('answer_relevancy'), 3)} |"
        )
        lines.append(
            f"| Context precision | "
            f"{_fmt_num(ragas.get('context_precision'), 3)} |"
        )
        lines.append(
            f"| Context recall | {_fmt_num(ragas.get('context_recall'), 3)} |"
        )
        if _num(ragas.get("n")) is not None:
            lines.append(f"| Samples (n) | {_fmt_int(ragas.get('n'))} |")
    else:
        lines.append("_No RAGAS-style metrics recorded._")
    if chart_link:
        lines.append("")
        lines.append(f"![Retrieval quality by method]({chart_link})")
    return "\n".join(lines)


def _agents_section(agents: dict | None, chart_link: str | None) -> str:
    lines = ["## Agents: MCP, memory, multi-agent", ""]
    if agents is None:
        lines.append(
            "_Agent results not run: missing `phase8_agents_results.json` "
            "(generate it with `python -m tiny_llm.multi_agent`)._"
        )
        return "\n".join(lines)
    if not agents:
        lines.append("_No agent results recorded._")
        return "\n".join(lines)
    mcp = _dict(agents.get("mcp"))
    memory = _dict(agents.get("memory"))
    multi = _dict(agents.get("multi_agent"))

    lines.append("### MCP")
    lines.append("")
    if mcp:
        tools = mcp.get("tools")
        if isinstance(tools, list):
            tools_text = ", ".join(str(tool) for tool in tools)
        else:
            tools_text = tools
        calls = mcp.get("calls")
        if isinstance(calls, list):
            ok_count = sum(
                1
                for call in calls
                if isinstance(call, dict) and call.get("ok")
            )
            calls_text = f"{len(calls)} ({ok_count} ok)"
        else:
            calls_text = _fmt_int(calls)
        lines.append("| Server | Tools | Roundtrip | Calls |")
        lines.append("|---|---|---|---:|")
        lines.append(
            f"| {_md_cell(mcp.get('server_name'))} | "
            f"{_md_cell(tools_text)} | "
            f"{_fmt_bool(mcp.get('roundtrip_ok'))} | {calls_text} |"
        )
        if isinstance(calls, list) and calls:
            lines.append("")
            lines.append("| Tool | OK | Output preview |")
            lines.append("|---|---|---|")
            for call in calls:
                if not isinstance(call, dict):
                    continue
                lines.append(
                    f"| {_md_cell(call.get('tool'))} | "
                    f"{_fmt_bool(call.get('ok'))} | "
                    f"{_md_cell(_truncate(call.get('output_preview'), 80))} |"
                )
    else:
        lines.append("_No MCP results recorded._")
    lines.append("")
    lines.append("### Memory")
    lines.append("")
    if memory:
        demo = memory.get("demo")
        demo_list = demo if isinstance(demo, list) else []
        demo_turns = _fmt_int(len(demo_list)) if isinstance(demo, list) else "—"
        lines.append(
            "| Short-term turns | Long-term facts | Recall hit rate | "
            "Demo turns |"
        )
        lines.append("|---:|---:|---:|---:|")
        lines.append(
            f"| {_fmt_int(memory.get('short_term_turns'))} | "
            f"{_fmt_int(memory.get('long_term_facts'))} | "
            f"{_fmt_pct(memory.get('recall_hit_rate'))} | "
            f"{demo_turns} |"
        )
        if demo_list:
            lines.append("")
            lines.append("| Turn | Query | Memory used | Answer preview |")
            lines.append("|---:|---|---|---|")
            for entry in demo_list:
                if not isinstance(entry, dict):
                    continue
                lines.append(
                    f"| {_fmt_int(entry.get('turn'))} | "
                    f"{_md_cell(_truncate(entry.get('query'), 40))} | "
                    f"{_fmt_bool(entry.get('memory_used'))} | "
                    f"{_md_cell(_truncate(entry.get('answer_preview'), 60))} |"
                )
    else:
        lines.append("_No memory results recorded._")
    lines.append("")
    lines.append("### Multi-agent")
    lines.append("")
    if multi:
        roles = multi.get("roles")
        if isinstance(roles, list):
            roles_text = ", ".join(str(role) for role in roles)
        else:
            roles_text = roles
        lines.append("| Roles | Turns | Tool calls | Critic verdict | Trace |")
        lines.append("|---|---:|---:|---|---|")
        lines.append(
            f"| {_md_cell(roles_text)} | {_fmt_int(multi.get('turns'))} | "
            f"{_fmt_int(multi.get('tool_calls'))} | "
            f"{_md_cell(multi.get('critic_verdict'))} | "
            f"{_md_cell(_trace_summary(multi.get('trace')))} |"
        )
        preview = multi.get("final_answer_preview")
        if preview:
            lines.append("")
            lines.append(
                f"**Final answer preview:** "
                f"{_md_cell(_truncate(preview, 200))}"
            )
    else:
        lines.append("_No multi-agent results recorded._")
    if chart_link:
        lines.append("")
        lines.append(
            "![Memory recall, multi-agent turns, and MCP calls]"
            f"({chart_link})"
        )
    return "\n".join(lines)


def _gateway_section(gateway: dict | None, chart_link: str | None) -> str:
    lines = [
        "## Gateway: observability, cache, rate limits, fallback, router",
        "",
    ]
    if gateway is None:
        lines.append(
            "_Gateway results not run: missing `phase8_gateway_results.json` "
            "(generate it with `python -m tiny_llm.gateway`)._"
        )
        return "\n".join(lines)
    if not gateway:
        lines.append("_No gateway results recorded._")
        return "\n".join(lines)
    observability = _dict(gateway.get("observability"))
    cache = _dict(gateway.get("cache"))
    rate_limit = _dict(gateway.get("rate_limit"))
    budget = _dict(gateway.get("budget"))
    fallback = _dict(gateway.get("fallback"))
    router = _dict(gateway.get("router"))

    lines.append("### Observability")
    lines.append("")
    if observability:
        metrics = _dict(observability.get("metrics"))
        latency = _dict(observability.get("latency_ms"))
        lines.append("| Metric | Value |")
        lines.append("|---|---:|")
        lines.append(f"| Traces | {_fmt_int(observability.get('traces'))} |")
        lines.append(f"| Spans | {_fmt_int(observability.get('spans'))} |")
        lines.append(
            f"| Requests total | {_fmt_int(metrics.get('requests_total'))} |"
        )
        lines.append(
            f"| Cache hits | {_fmt_int(metrics.get('cache_hits'))} |"
        )
        lines.append(
            f"| Cache misses | {_fmt_int(metrics.get('cache_misses'))} |"
        )
        lines.append(
            f"| Rate limited | {_fmt_int(metrics.get('rate_limited'))} |"
        )
        lines.append(f"| Fallbacks | {_fmt_int(metrics.get('fallbacks'))} |")
        lines.append(f"| Errors | {_fmt_int(metrics.get('errors'))} |")
        lines.append(
            f"| Latency p50 (ms) | {_fmt_num(latency.get('p50'), 1)} |"
        )
        lines.append(
            f"| Latency p95 (ms) | {_fmt_num(latency.get('p95'), 1)} |"
        )
    else:
        lines.append("_No observability results recorded._")
    lines.append("")
    lines.append("### Cache")
    lines.append("")
    if cache:
        lines.append("| Hits | Misses | Hit rate | Semantic hits | Exact hits |")
        lines.append("|---:|---:|---:|---:|---:|")
        lines.append(
            f"| {_fmt_int(cache.get('hits'))} | "
            f"{_fmt_int(cache.get('misses'))} | "
            f"{_fmt_pct(cache.get('hit_rate'))} | "
            f"{_fmt_int(cache.get('semantic_hits'))} | "
            f"{_fmt_int(cache.get('exact_hits'))} |"
        )
    else:
        lines.append("_No cache results recorded._")
    lines.append("")
    lines.append("### Rate limits")
    lines.append("")
    if rate_limit:
        lines.append("| Allowed | Rejected | Rejected users |")
        lines.append("|---:|---:|---:|")
        lines.append(
            f"| {_fmt_int(rate_limit.get('allowed'))} | "
            f"{_fmt_int(rate_limit.get('rejected'))} | "
            f"{_count_value(rate_limit.get('rejected_users'))} |"
        )
    else:
        lines.append("_No rate-limit results recorded._")
    lines.append("")
    lines.append("### Budget")
    lines.append("")
    if budget:
        lines.append("| Users over budget | Rejected requests |")
        lines.append("|---:|---:|")
        lines.append(
            f"| {_count_value(budget.get('users_over_budget'))} | "
            f"{_fmt_int(budget.get('rejected_requests'))} |"
        )
    else:
        lines.append("_No budget results recorded._")
    lines.append("")
    lines.append("### Fallback")
    lines.append("")
    if fallback:
        lines.append(
            "| Primary calls | Fallback calls | Fallback successes | "
            "Fallback rate |"
        )
        lines.append("|---:|---:|---:|---:|")
        lines.append(
            f"| {_fmt_int(fallback.get('primary_calls'))} | "
            f"{_fmt_int(fallback.get('fallback_calls'))} | "
            f"{_fmt_int(fallback.get('fallback_successes'))} | "
            f"{_fmt_pct(fallback.get('fallback_rate'))} |"
        )
    else:
        lines.append("_No fallback results recorded._")
    lines.append("")
    lines.append("### Router")
    lines.append("")
    routes = _router_routes(router)
    accuracy = _router_accuracy(gateway)
    decisions = router.get("decisions")
    if routes or accuracy is not None or isinstance(decisions, list):
        lines.append("| Metric | Value |")
        lines.append("|---|---:|")
        for route, count in routes.items():
            lines.append(
                f"| Route: {_md_cell(route)} | {_fmt_int(count)} |"
            )
        if isinstance(decisions, list):
            lines.append(f"| Decisions | {_fmt_int(len(decisions))} |")
        lines.append(f"| Router accuracy | {_fmt_pct(accuracy)} |")
    else:
        lines.append("_No router results recorded._")
    if chart_link:
        lines.append("")
        lines.append(
            "![Gateway cache, rate limits, fallbacks, and routes]"
            f"({chart_link})"
        )
    return "\n".join(lines)


def _caveats_section(judge: dict | None) -> str:
    human_path = None
    if isinstance(judge, dict):
        human = judge.get("human_labels")
        if isinstance(human, dict) and human.get("path"):
            human_path = str(human.get("path"))
    if human_path:
        human_note = (
            f"the human-label sheet (`{human_path}`) is a blank template for "
            "the user to fill in; human agreement is reported as not yet "
            "available until labels are added"
        )
    else:
        human_note = (
            "the human-label sheet is a blank template for the user to fill "
            "in; human agreement is reported as not yet available until "
            "labels are added"
        )
    bullets = [
        "**Local LLM judge:** the local LLM judge is a 0.5B open-weights "
        "model (not a frontier judge); its scores are useful for relative "
        "comparisons and regression checks, not as ground truth.",
        f"**Human labels:** {human_note}.",
        "**vLLM/SGLang comparison:** a head-to-head against vLLM or SGLang "
        "requires a Linux/CUDA environment (the Docker daemon is not running "
        "and WSL is stopped on this laptop), so the serving benchmark "
        "compares the local PyTorch engines only.",
        "**Gateway benchmark:** the gateway benchmark uses deterministic "
        "stub generators, so latency and cache numbers measure gateway "
        "overhead rather than model quality.",
        "**RAG fallbacks:** RAG embeddings and the reranker fall back to "
        "hashing/lexical scoring if the models can't be downloaded, so "
        "dense and rerank numbers may reflect the fallback rather than a "
        "pretrained model.",
        "**RAG QA set:** the 20 questions are phrase-based (`Which story "
        "mentions <phrase>?`), which plays to BM25's lexical strength; "
        "dense and hybrid retrieval would close the gap on paraphrased "
        "questions that share few words with the source story.",
        "**Serving latency tradeoff:** the contiguous baseline serves one "
        "request at a time (low per-request latency, low throughput), while "
        "the paged engine batches requests (higher throughput, higher "
        "per-request TTFT/latency because later requests wait for a batch "
        "slot); chunked prefill adds overhead on these short prompts.",
        "**MCP transport:** the MCP roundtrip may fall back to in-process "
        "calls if stdio fails; `roundtrip_ok` records whether the real "
        "stdio path succeeded.",
    ]
    return "## Caveats\n\n" + "\n".join(f"- {bullet}" for bullet in bullets)


def _reproduce_section() -> str:
    return "\n".join(
        [
            "## Reproduce",
            "",
            "```bash",
            "python -m tiny_llm.paged_kv",
            "python -m tiny_llm.llm_judge",
            "python -m tiny_llm.golden_set",
            "python -m tiny_llm.rag_eval",
            "python -m tiny_llm.multi_agent",
            "python -m tiny_llm.gateway",
            "python -m tiny_llm.phase8_report",
            "```",
            "",
            "`python -m tiny_llm.phase8_report` reads "
            "`reports/phase8_*_results.json` and writes `reports/phase8.md` "
            "plus the five charts in `reports/`. Use `--results-dir`, "
            "`--out`, and `--chart-dir` to override the defaults.",
            "",
            "Fill in the human-label sheet referenced by `human_labels.path` "
            "in `phase8_judge_results.json`, then re-run "
            "`python -m tiny_llm.llm_judge` and "
            "`python -m tiny_llm.phase8_report` to compute human agreement.",
        ]
    )


def _pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    return plt


def _save_fig(fig, plt, chart_path: Path) -> None:
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)


def _render_serving_chart(engines: dict, chart_path: Path) -> bool:
    plt = _pyplot()
    if plt is None or not isinstance(engines, dict) or not engines:
        return False
    rows: list[tuple[str, float | None, float | None, float | None]] = []
    for name in _ordered_engines(engines):
        engine = _dict(engines.get(name))
        tps = _num(engine.get("throughput_tok_s"))
        ttft50 = _num(engine.get("ttft_ms_p50"))
        ttft95 = _num(engine.get("ttft_ms_p95"))
        if tps is None and ttft50 is None and ttft95 is None:
            continue
        rows.append((name, tps, ttft50, ttft95))
    if not rows:
        return False
    labels = [row[0] for row in rows]
    x = list(range(len(rows)))
    fig, axes = plt.subplots(
        1, 2, figsize=(max(9.0, 1.7 * len(rows) + 3.0), 4.4)
    )
    ax = axes[0]
    tps_values = [row[1] if row[1] is not None else 0.0 for row in rows]
    bars = ax.bar(x, tps_values, color="tab:blue")
    top = max(tps_values + [1.0])
    for bar, value in zip(bars, [row[1] for row in rows]):
        if value is None:
            continue
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + top * 0.02,
            f"{value:.1f}",
            ha="center",
            va="bottom",
            fontsize=7,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("tok/s")
    ax.set_title("Throughput (tok/s)")
    ax.set_ylim(0, top * 1.2)
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[1]
    width = 0.38
    p50_values = [row[2] if row[2] is not None else 0.0 for row in rows]
    p95_values = [row[3] if row[3] is not None else 0.0 for row in rows]
    bars50 = ax.bar(
        [i - width / 2 for i in x],
        p50_values,
        width=width,
        color="tab:orange",
        label="TTFT p50",
    )
    bars95 = ax.bar(
        [i + width / 2 for i in x],
        p95_values,
        width=width,
        color="tab:red",
        label="TTFT p95",
    )
    top = max(p50_values + p95_values + [1.0])
    for bars_group, values in (
        (bars50, [row[2] for row in rows]),
        (bars95, [row[3] for row in rows]),
    ):
        for bar, value in zip(bars_group, values):
            if value is None:
                continue
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + top * 0.02,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("ms")
    ax.set_title("Time to first token (ms)")
    ax.set_ylim(0, top * 1.2)
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle("Serving engines: throughput and TTFT")
    fig.tight_layout()
    _save_fig(fig, plt, chart_path)
    return True


def _render_judge_chart(
    judge: dict | None, golden: dict | None, chart_path: Path
) -> bool:
    plt = _pyplot()
    if plt is None:
        return False
    scores: list[tuple[str, float]] = []
    if isinstance(judge, dict):
        info = _dict(judge.get("judge"))
        rubric = _dict(judge.get("rubric"))
        mean = _num(info.get("mean_score"))
        rubric_mean = _num(rubric.get("mean_score"))
        if mean is not None:
            scores.append(("Judge mean", mean))
        if rubric_mean is not None:
            scores.append(("Rubric mean", rubric_mean))
    categories = _golden_categories(golden)
    if not scores and not categories:
        return False
    panels = int(bool(scores)) + int(bool(categories))
    fig, axes = plt.subplots(1, panels, figsize=(5.4 * panels, 4.4))
    if panels == 1:
        axes = [axes]
    index = 0
    if scores:
        ax = axes[index]
        index += 1
        labels = [item[0] for item in scores]
        values = [item[1] for item in scores]
        colors = ["tab:blue", "tab:green", "tab:orange", "tab:purple"][
            : len(values)
        ]
        bars = ax.bar(labels, values, color=colors)
        top = max(values + [5.0])
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + top * 0.02,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_ylim(0, top * 1.15)
        ax.set_ylabel("Mean score (1–5)")
        ax.set_title("LLM judge vs rubric")
        ax.grid(True, axis="y", alpha=0.3)
    if categories:
        ax = axes[index]
        names = list(categories.keys())
        rates = [
            (
                100.0 * categories[name]["pass_rate"]
                if categories[name].get("pass_rate") is not None
                else 0.0
            )
            for name in names
        ]
        bars = ax.bar(names, rates, color="tab:purple")
        for bar, value in zip(bars, rates):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 2.0,
                f"{value:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7,
            )
        ax.set_ylim(0, 108)
        ax.set_ylabel("Pass rate (%)")
        ax.set_title("Golden-set pass rate by category")
        ax.tick_params(axis="x", rotation=20)
        ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    _save_fig(fig, plt, chart_path)
    return True


def _render_rag_chart(retrieval: dict, chart_path: Path) -> bool:
    plt = _pyplot()
    if plt is None or not isinstance(retrieval, dict) or not retrieval:
        return False
    rows: list[tuple[str, list[float | None]]] = []
    for method in _ordered_methods(retrieval):
        row = _dict(retrieval.get(method))
        values = [
            _num(row.get("recall_at_k")),
            _num(row.get("mrr")),
            _num(row.get("ndcg_at_k")),
        ]
        if all(value is None for value in values):
            continue
        rows.append((method, values))
    if not rows:
        return False
    x = list(range(len(rows)))
    width = 0.26
    fig, ax = plt.subplots(
        figsize=(max(7.0, 1.5 * len(rows) + 2.5), 4.4)
    )
    series = (
        ("Recall@k", "tab:blue"),
        ("MRR", "tab:orange"),
        ("nDCG@k", "tab:green"),
    )
    for index, (label, color) in enumerate(series):
        values = [
            row[1][index] if row[1][index] is not None else 0.0
            for row in rows
        ]
        offsets = [position + (index - 1) * width for position in x]
        bars = ax.bar(offsets, values, width=width, color=color, label=label)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.02,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [row[0] for row in rows], rotation=15, ha="right", fontsize=8
    )
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Retrieval quality by method")
    ax.legend(fontsize=8, loc="upper right", ncol=3, frameon=False)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    _save_fig(fig, plt, chart_path)
    return True


def _render_agents_chart(agents: dict | None, chart_path: Path) -> bool:
    plt = _pyplot()
    if plt is None or not isinstance(agents, dict) or not agents:
        return False
    summary = _dict(agents.get("summary"))
    memory = _dict(agents.get("memory"))
    mcp = _dict(agents.get("mcp"))
    multi = _dict(agents.get("multi_agent"))
    labels: list[str] = []
    values: list[float] = []
    colors: list[str] = []
    suffixes: list[str] = []
    recall = _num(summary.get("memory_recall_hit_rate"))
    if recall is None:
        recall = _num(memory.get("recall_hit_rate"))
    if recall is not None:
        if recall <= 1.0:
            recall *= 100.0
        labels.append("Memory recall (%)")
        values.append(recall)
        colors.append("tab:green")
        suffixes.append("%")
    turns = _num(summary.get("multi_agent_turns"))
    if turns is None:
        turns = _num(multi.get("turns"))
    if turns is not None:
        labels.append("Multi-agent turns")
        values.append(turns)
        colors.append("tab:blue")
        suffixes.append("")
    calls = mcp.get("calls")
    call_count = float(len(calls)) if isinstance(calls, list) else _num(calls)
    if call_count is not None:
        labels.append("MCP calls")
        values.append(call_count)
        colors.append("tab:orange")
        suffixes.append("")
    if not labels:
        return False
    fig, ax = plt.subplots(
        figsize=(max(6.5, 1.5 * len(labels) + 2.0), 4.2)
    )
    bars = ax.bar(labels, values, color=colors)
    top = max(values + [1.0])
    for bar, value, suffix in zip(bars, values, suffixes):
        text = f"{value:.0f}{suffix}" if suffix else f"{value:.0f}"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + top * 0.02,
            text,
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_ylim(0, top * 1.2)
    ax.set_ylabel("Value")
    ax.set_title("Agents: memory recall, multi-agent turns, MCP calls")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    _save_fig(fig, plt, chart_path)
    return True


def _render_gateway_chart(gateway: dict | None, chart_path: Path) -> bool:
    plt = _pyplot()
    if plt is None or not isinstance(gateway, dict) or not gateway:
        return False
    cache = _dict(gateway.get("cache"))
    rate_limit = _dict(gateway.get("rate_limit"))
    fallback = _dict(gateway.get("fallback"))
    router = _dict(gateway.get("router"))
    items: list[tuple[str, float, str]] = []
    for label, value, color in (
        ("Cache hits", _num(cache.get("hits")), "tab:green"),
        ("Cache misses", _num(cache.get("misses")), "tab:red"),
        ("Rate limited", _num(rate_limit.get("rejected")), "tab:orange"),
        ("Fallbacks", _num(fallback.get("fallback_calls")), "tab:purple"),
    ):
        if value is not None:
            items.append((label, value, color))
    routes = _router_routes(router)
    ordered_routes = [name for name in ROUTE_ORDER if name in routes]
    ordered_routes.extend(name for name in routes if name not in ordered_routes)
    for route in ordered_routes:
        items.append((f"Route: {route}", routes[route], "tab:blue"))
    if not items:
        return False
    labels = [item[0] for item in items]
    values = [item[1] for item in items]
    colors = [item[2] for item in items]
    fig, ax = plt.subplots(
        figsize=(max(7.0, 1.1 * len(labels) + 2.0), 4.4)
    )
    bars = ax.bar(labels, values, color=colors)
    top = max(values + [1.0])
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + top * 0.02,
            f"{value:.0f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_ylim(0, top * 1.2)
    ax.set_ylabel("Count")
    ax.set_title("Gateway: cache, rate limits, fallbacks, and routes")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    _save_fig(fig, plt, chart_path)
    return True


def _safe_chart(render, *args) -> bool:
    try:
        return bool(render(*args))
    except Exception:
        return False


def _load_results(results_dir: Path) -> dict[str, dict | None]:
    loaded: dict[str, dict | None] = {}
    for key, filename in RESULTS_FILES.items():
        path = results_dir / filename
        try:
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            loaded[key] = None
            continue
        loaded[key] = data if isinstance(data, dict) else None
    return loaded


def _build_report(
    results_dir: str | Path = "reports",
    out_path: str | Path = DEFAULT_OUT,
    chart_dir: str | Path = DEFAULT_CHART_DIR,
) -> tuple[str, dict[str, bool]]:
    results_dir = Path(results_dir)
    out_path = Path(out_path)
    chart_dir = Path(chart_dir)
    loaded = _load_results(results_dir)

    chart_paths = {
        key: chart_dir / filename for key, filename in CHART_FILES.items()
    }
    written = {
        "serving": _safe_chart(
            _render_serving_chart,
            _dict(_dict(loaded.get("serving")).get("engines")),
            chart_paths["serving"],
        ),
        "judge": _safe_chart(
            _render_judge_chart,
            loaded.get("judge"),
            loaded.get("golden"),
            chart_paths["judge"],
        ),
        "rag": _safe_chart(
            _render_rag_chart,
            _dict(_dict(loaded.get("rag")).get("retrieval")),
            chart_paths["rag"],
        ),
        "agents": _safe_chart(
            _render_agents_chart,
            loaded.get("agents"),
            chart_paths["agents"],
        ),
        "gateway": _safe_chart(
            _render_gateway_chart,
            loaded.get("gateway"),
            chart_paths["gateway"],
        ),
    }
    links = {
        key: (
            _relative_chart_link(chart_paths[key], out_path)
            if written[key]
            else None
        )
        for key in chart_paths
    }

    sections = [
        "# Phase 8 — Production AI engineering: serving, evals, RAG, "
        "agents, and observability",
        _verdict(loaded),
    ]
    if not any(written.values()):
        sections.append(
            "_Charts skipped: matplotlib is unavailable or chart data is "
            "missing._"
        )
    sections.extend(
        [
            _serving_section(loaded.get("serving"), links["serving"]),
            _evals_section(
                loaded.get("judge"), loaded.get("golden"), links["judge"]
            ),
            _rag_section(loaded.get("rag"), links["rag"]),
            _agents_section(loaded.get("agents"), links["agents"]),
            _gateway_section(loaded.get("gateway"), links["gateway"]),
            _caveats_section(loaded.get("judge")),
            _reproduce_section(),
        ]
    )
    markdown = (
        "\n\n".join(section.strip() for section in sections if section.strip())
        + "\n"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")
    return markdown, written


def build_report(
    results_dir: str | Path = "reports",
    out_path: str | Path = DEFAULT_OUT,
    chart_dir: str | Path = DEFAULT_CHART_DIR,
) -> Path:
    """Render the Phase 8 report and charts, write the markdown, and return the output path."""
    out_path = Path(out_path)
    _build_report(
        results_dir=results_dir,
        out_path=out_path,
        chart_dir=chart_dir,
    )
    return out_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render the Phase 8 production AI engineering report."
    )
    parser.add_argument(
        "--results-dir",
        default="reports",
        help="directory containing phase8_*_results.json (default: reports)",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT,
        help=f"markdown output path (default: {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--chart-dir",
        default=DEFAULT_CHART_DIR,
        help=f"directory for chart PNGs (default: {DEFAULT_CHART_DIR})",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    _, written = _build_report(
        results_dir=args.results_dir,
        out_path=args.out,
        chart_dir=args.chart_dir,
    )
    print(f"Wrote report: {args.out}")
    chart_dir = Path(args.chart_dir)
    for key, filename in CHART_FILES.items():
        path = chart_dir / filename
        if written[key]:
            print(f"Wrote chart: {path}")
        else:
            print(
                "Skipped chart (matplotlib unavailable or chart data missing): "
                f"{path}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
