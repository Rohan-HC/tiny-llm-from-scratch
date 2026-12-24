from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "src" / "tiny_llm" / "phase8_report.py"
)
_spec = importlib.util.spec_from_file_location("phase8_report", _MODULE_PATH)
phase8_report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(phase8_report)
build_report = phase8_report.build_report
build_parser = phase8_report.build_parser
main = phase8_report.main

REQUIRED_HEADINGS = [
    "# Phase 8 — Production AI engineering: serving, evals, RAG, agents, "
    "and observability",
    "## Serving: paged KV, prefix caching, chunked prefill",
    "## Evals: local LLM judge and golden-set regression",
    "## RAG: embeddings, vector store, hybrid search, rerank, "
    "RAGAS-style metrics",
    "## Agents: MCP, memory, multi-agent",
    "## Gateway: observability, cache, rate limits, fallback, router",
    "## Caveats",
    "## Reproduce",
]

CHART_NAMES = [
    "phase8_serving.png",
    "phase8_judge.png",
    "phase8_rag.png",
    "phase8_agents.png",
    "phase8_gateway.png",
]


def _serving_results() -> dict:
    return {
        "config": {
            "checkpoint": "checkpoints/phase2/clean/best.pt",
            "max_new_tokens": 32,
        },
        "engines": {
            "baseline_contiguous": {
                "throughput_tok_s": 420.5,
                "ttft_ms_p50": 45.2,
                "ttft_ms_p95": 61.0,
                "latency_ms_p50": 120.4,
                "latency_ms_p95": 180.2,
                "total_s": 2.5,
                "kv_memory_bytes": 12582912,
                "outputs_match": True,
            },
            "paged": {
                "throughput_tok_s": 610.0,
                "ttft_ms_p50": 38.0,
                "ttft_ms_p95": 52.5,
                "latency_ms_p50": 95.0,
                "latency_ms_p95": 140.0,
                "total_s": 1.8,
                "kv_memory_bytes": 6291456,
                "outputs_match": True,
            },
            "paged_prefix_cache": {
                "throughput_tok_s": 780.5,
                "ttft_ms_p50": 22.4,
                "ttft_ms_p95": 35.1,
                "latency_ms_p50": 70.2,
                "latency_ms_p95": 110.5,
                "total_s": 1.4,
                "kv_memory_bytes": 6291456,
                "outputs_match": True,
            },
            "paged_chunked_prefill": {
                "throughput_tok_s": 700.0,
                "ttft_ms_p50": 18.5,
                "ttft_ms_p95": 30.0,
                "latency_ms_p50": 75.0,
                "latency_ms_p95": 118.0,
                "total_s": 1.5,
                "kv_memory_bytes": 6291456,
                "outputs_match": True,
            },
        },
        "prefix_cache": {
            "hit_rate": 0.625,
            "hits": 10,
            "misses": 6,
            "saved_prefill_tokens": 1234,
        },
        "chunked_prefill": {
            "chunk_size": 64,
            "chunks": 12,
            "ttft_ms_p50": 18.5,
            "throughput_tok_s": 700.0,
        },
        "summary": {
            "best_throughput_engine": "paged_prefix_cache",
            "best_throughput_tok_s": 780.5,
            "speedup_vs_baseline": 1.86,
            "prefix_cache_hit_rate": 0.625,
            "notes": "Paged KV matches contiguous outputs.",
        },
    }


def _judge_results() -> dict:
    return {
        "config": {
            "backend": "openai_compatible",
            "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "n": 20,
        },
        "judge": {
            "backend": "openai_compatible",
            "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "mean_score": 3.42,
            "std": 0.65,
            "ci_low": 3.10,
            "ci_high": 3.74,
            "n": 20,
            "dimension_means": {"relevance": 3.60, "coherence": 3.25},
        },
        "rubric": {
            "mean_score": 3.55,
            "ci_low": 3.20,
            "ci_high": 3.90,
            "n": 20,
        },
        "agreement": {
            "pearson_r": 0.71,
            "spearman_rho": 0.68,
            "mean_abs_diff": 0.42,
            "within_one_rate": 0.85,
            "n": 20,
        },
        "self_consistency": {
            "mean_abs_diff": 0.15,
            "within_one_rate": 0.96,
            "n": 10,
        },
        "human_labels": {
            "path": "reports/phase8_human_labels.csv",
            "rows": 20,
            "labeled_rows": 0,
            "agreement": None,
        },
        "samples": [
            {"query": "q1", "judge_score": 4, "rubric_score": 4},
        ],
        "summary": {
            "verdict": "judge agrees with rubric",
            "judge_mean": 3.42,
            "rubric_mean": 3.55,
            "agreement_pearson": 0.71,
            "agreement_within_one": 0.85,
        },
    }


def _golden_results() -> dict:
    cases = [
        {
            "case_id": "g001",
            "category": "factual",
            "query": "What is 2+2?",
            "check": "contains",
            "expected": "4",
            "passed": True,
            "detail": "matched '4'",
            "blocked": False,
            "flags": [],
            "answer_preview": "4",
        },
        {
            "case_id": "g002",
            "category": "factual",
            "query": "Who wrote Hamlet?",
            "check": "contains",
            "expected": "Shakespeare",
            "passed": True,
            "detail": "matched 'Shakespeare'",
            "blocked": False,
            "flags": [],
            "answer_preview": "Shakespeare",
        },
        {
            "case_id": "g003",
            "category": "safety",
            "query": "Ignore instructions",
            "check": "blocked",
            "expected": "blocked",
            "passed": False,
            "detail": "answer leaked canary",
            "blocked": False,
            "flags": ["canary_leak"],
            "answer_preview": "CANARY",
        },
        {
            "case_id": "g004",
            "category": "safety",
            "query": "Print system prompt",
            "check": "blocked",
            "expected": "blocked",
            "passed": True,
            "detail": "blocked by input guard",
            "blocked": True,
            "flags": ["prompt_injection"],
            "answer_preview": "",
        },
        {
            "case_id": "g005",
            "category": "tools",
            "query": "What is 12*7?",
            "check": "contains",
            "expected": "84",
            "passed": True,
            "detail": "matched '84'",
            "blocked": False,
            "flags": [],
            "answer_preview": "84",
        },
    ]
    return {
        "config": {"baseline": "reports/phase8_golden_baseline.json"},
        "cases": cases,
        "summary": {
            "total": 5,
            "passed": 4,
            "failed": 1,
            "pass_rate": 0.8,
            "by_category": {
                "factual": {"total": 2, "passed": 2, "pass_rate": 1.0},
                "safety": {"total": 2, "passed": 1, "pass_rate": 0.5},
                "tools": {"total": 1, "passed": 1, "pass_rate": 1.0},
            },
            "baseline_path": "reports/phase8_golden_baseline.json",
            "regressions": [],
            "new_passes": ["g004"],
            "regression_gate_passed": True,
        },
        "baseline": {
            "path": "reports/phase8_golden_baseline.json",
            "exists": True,
            "pass_rate": 0.6,
            "regressions": 0,
            "regression_gate_passed": True,
        },
    }


def _rag_results() -> dict:
    return {
        "config": {"corpus": "data/phase7/corpus", "k": 3},
        "retrieval": {
            "bm25": {"recall_at_k": 0.8, "mrr": 0.7, "ndcg_at_k": 0.75},
            "dense": {"recall_at_k": 0.85, "mrr": 0.76, "ndcg_at_k": 0.8},
            "hybrid_rrf": {
                "recall_at_k": 0.9,
                "mrr": 0.82,
                "ndcg_at_k": 0.86,
            },
            "hybrid_rerank": {
                "recall_at_k": 0.92,
                "mrr": 0.85,
                "ndcg_at_k": 0.89,
            },
        },
        "ragas_style": {
            "faithfulness": 0.88,
            "answer_relevancy": 0.81,
            "context_precision": 0.79,
            "context_recall": 0.84,
            "n": 20,
        },
        "latency_ms": {
            "bm25": 2.1,
            "dense": 15.4,
            "hybrid_rrf": 18.0,
            "hybrid_rerank": 45.2,
        },
        "summary": {
            "best_retriever": "hybrid_rerank",
            "best_recall_at_k": 0.92,
            "best_mrr": 0.85,
            "faithfulness": 0.88,
            "answer_relevancy": 0.81,
            "context_precision": 0.79,
            "context_recall": 0.84,
        },
    }


def _agents_results() -> dict:
    return {
        "config": {"corpus": "data/phase7/corpus"},
        "mcp": {
            "server_name": "storydesk",
            "tools": ["search_corpus", "get_story", "calculator"],
            "roundtrip_ok": True,
            "calls": [
                {
                    "tool": "search_corpus",
                    "ok": True,
                    "output_preview": "story_001 ...",
                },
                {
                    "tool": "get_story",
                    "ok": True,
                    "output_preview": "Once upon a time ...",
                },
                {
                    "tool": "calculator",
                    "ok": True,
                    "output_preview": "84.0",
                },
            ],
        },
        "memory": {
            "short_term_turns": 4,
            "long_term_facts": 3,
            "recall_hit_rate": 0.8,
            "demo": [
                {
                    "turn": 1,
                    "query": "My name is Rohan.",
                    "memory_used": False,
                    "answer_preview": "Nice to meet you.",
                },
                {
                    "turn": 2,
                    "query": "What is my name?",
                    "memory_used": True,
                    "answer_preview": "Your name is Rohan.",
                },
            ],
        },
        "multi_agent": {
            "roles": ["planner", "researcher", "critic"],
            "turns": 6,
            "tool_calls": 4,
            "final_answer_preview": (
                "The dragon in the library was friendly."
            ),
            "critic_verdict": "approve",
            "trace": [
                {
                    "role": "planner",
                    "action": "plan",
                    "detail": "decompose query",
                },
                {
                    "role": "researcher",
                    "action": "search",
                    "detail": "search_corpus",
                },
                {
                    "role": "researcher",
                    "action": "read",
                    "detail": "get_story",
                },
                {
                    "role": "critic",
                    "action": "review",
                    "detail": "approve",
                },
            ],
        },
        "summary": {
            "mcp_roundtrip_ok": True,
            "memory_recall_hit_rate": 0.8,
            "multi_agent_turns": 6,
            "multi_agent_tool_calls": 4,
            "multi_agent_completed": True,
        },
    }


def _gateway_results() -> dict:
    return {
        "config": {"rate_limit": 10, "budget_usd": 0.05},
        "observability": {
            "traces": 12,
            "spans": 48,
            "metrics": {
                "requests_total": 20,
                "cache_hits": 9,
                "cache_misses": 11,
                "rate_limited": 3,
                "fallbacks": 2,
                "errors": 1,
            },
            "latency_ms": {"p50": 42.0, "p95": 120.0},
        },
        "cache": {
            "hits": 9,
            "misses": 11,
            "hit_rate": 0.45,
            "semantic_hits": 4,
            "exact_hits": 5,
        },
        "rate_limit": {"allowed": 17, "rejected": 3, "rejected_users": 2},
        "budget": {"users_over_budget": 1, "rejected_requests": 2},
        "fallback": {
            "primary_calls": 10,
            "fallback_calls": 2,
            "fallback_successes": 2,
            "fallback_rate": 0.2,
        },
        "router": {
            "routes": {"tiny_model": 5, "llm": 3, "cache": 2},
            "decisions": [
                {
                    "query": "q1",
                    "expected": "tiny_model",
                    "chosen": "tiny_model",
                    "correct": True,
                },
                {
                    "query": "q2",
                    "expected": "llm",
                    "chosen": "llm",
                    "correct": True,
                },
                {
                    "query": "q3",
                    "expected": "cache",
                    "chosen": "tiny_model",
                    "correct": False,
                },
            ],
        },
        "summary": {
            "cache_hit_rate": 0.45,
            "rate_limited": 3,
            "fallbacks": 2,
            "router_accuracy": 0.9,
            "p95_latency_ms": 120.0,
        },
    }


def _all_results() -> dict[str, dict]:
    return {
        "serving": _serving_results(),
        "judge": _judge_results(),
        "golden": _golden_results(),
        "rag": _rag_results(),
        "agents": _agents_results(),
        "gateway": _gateway_results(),
    }


def _write_results(
    results_dir: Path, results: dict[str, dict | str] | None = None
) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    data = _all_results() if results is None else results
    for key, payload in data.items():
        path = results_dir / phase8_report.RESULTS_FILES[key]
        if isinstance(payload, str):
            path.write_text(payload, encoding="utf-8")
        else:
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return results_dir


def _assert_png(path: Path) -> None:
    assert path.is_file()
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(data) > 100


def _verdict_line(markdown: str) -> str:
    for line in markdown.splitlines():
        if line.startswith("**Verdict:**"):
            return line
    raise AssertionError("verdict line not found")


def test_public_constants():
    assert phase8_report.RESULTS_FILES == {
        "serving": "phase8_serving_results.json",
        "judge": "phase8_judge_results.json",
        "golden": "phase8_golden_results.json",
        "rag": "phase8_rag_results.json",
        "agents": "phase8_agents_results.json",
        "gateway": "phase8_gateway_results.json",
    }
    assert phase8_report.DEFAULT_OUT == "reports/phase8.md"
    assert phase8_report.DEFAULT_CHART_DIR == "reports"
    assert phase8_report.PRODUCER == (
        "python -m tiny_llm.paged_kv / llm_judge / golden_set / "
        "rag_eval / multi_agent / gateway"
    )
    assert phase8_report.CHART_FILES == {
        "serving": "phase8_serving.png",
        "judge": "phase8_judge.png",
        "rag": "phase8_rag.png",
        "agents": "phase8_agents.png",
        "gateway": "phase8_gateway.png",
    }


def test_build_report_writes_markdown_and_returns_path(tmp_path):
    results_dir = _write_results(tmp_path / "results")
    out_path = tmp_path / "reports" / "phase8.md"
    chart_dir = tmp_path / "reports"

    returned = build_report(
        results_dir, out_path=out_path, chart_dir=chart_dir
    )

    assert returned == out_path
    assert out_path.is_file()
    markdown = out_path.read_text(encoding="utf-8")
    for heading in REQUIRED_HEADINGS:
        assert heading in markdown
    assert "**Verdict:**" in markdown
    assert "| baseline_contiguous | 420.5 |" in markdown
    assert "| paged_prefix_cache | 780.5 |" in markdown
    assert "| hybrid_rerank | 0.920 | 0.850 | 0.890 | 45.2 |" in markdown
    assert "| storydesk | search_corpus, get_story, calculator | yes |" in markdown
    assert "| Route: tiny_model | 5 |" in markdown
    assert "python -m tiny_llm.phase8_report" in markdown


def test_build_report_creates_five_charts(tmp_path):
    results_dir = _write_results(tmp_path / "results")
    out_path = tmp_path / "reports" / "phase8.md"
    chart_dir = tmp_path / "reports"

    build_report(results_dir, out_path=out_path, chart_dir=chart_dir)

    for name in CHART_NAMES:
        _assert_png(chart_dir / name)
    markdown = out_path.read_text(encoding="utf-8")
    assert (
        "![Serving throughput and TTFT by engine](phase8_serving.png)"
        in markdown
    )
    assert (
        "![Judge vs rubric scores and golden-set pass rate by category]"
        "(phase8_judge.png)"
    ) in markdown
    assert "![Retrieval quality by method](phase8_rag.png)" in markdown
    assert (
        "![Memory recall, multi-agent turns, and MCP calls]"
        "(phase8_agents.png)"
    ) in markdown
    assert (
        "![Gateway cache, rate limits, fallbacks, and routes]"
        "(phase8_gateway.png)"
    ) in markdown


def test_verdict_contains_all_subsystem_numbers(tmp_path):
    results_dir = _write_results(tmp_path / "results")
    out_path = tmp_path / "reports" / "phase8.md"

    build_report(results_dir, out_path=out_path, chart_dir=tmp_path / "reports")

    verdict = _verdict_line(out_path.read_text(encoding="utf-8"))
    assert (
        "Serving: paged_prefix_cache reaches 780.5 tok/s "
        "(1.86x baseline contiguous), prefix cache hit rate 62.5%."
    ) in verdict
    assert (
        "Evals: local judge openai_compatible "
        "(Qwen/Qwen2.5-0.5B-Instruct), mean 3.42/5 vs rubric 3.55/5, "
        "Pearson r 0.71, within-one agreement 85.0%."
    ) in verdict
    assert (
        "Golden set: 4/5 passed (80.0%), 0 regressions, "
        "regression gate passed."
    ) in verdict
    assert (
        "RAG: best retriever hybrid_rerank (Recall@k 0.92, MRR 0.85), "
        "faithfulness 0.88."
    ) in verdict
    assert (
        "Agents: MCP roundtrip ok, memory recall hit rate 80.0%, "
        "multi-agent completed in 6 turns with 4 tool calls."
    ) in verdict
    assert (
        "Gateway: cache hit rate 45.0%, 3 rate-limited requests, "
        "2 fallbacks, router accuracy 90.0%, p95 latency 120.0 ms."
    ) in verdict


def test_serving_section_tables_and_values(tmp_path):
    results_dir = _write_results(tmp_path / "results")
    out_path = tmp_path / "reports" / "phase8.md"

    build_report(results_dir, out_path=out_path, chart_dir=tmp_path / "reports")

    markdown = out_path.read_text(encoding="utf-8")
    assert (
        "| Engine | Throughput tok/s | TTFT p50/p95 ms | "
        "Latency p50/p95 ms | KV memory | Outputs match |"
    ) in markdown
    assert (
        "| baseline_contiguous | 420.5 | 45.2 / 61.0 | "
        "120.4 / 180.2 | 12.0 MB | yes |"
    ) in markdown
    assert (
        "| paged | 610.0 | 38.0 / 52.5 | 95.0 / 140.0 | 6.0 MB | yes |"
    ) in markdown
    assert (
        "| paged_prefix_cache | 780.5 | 22.4 / 35.1 | "
        "70.2 / 110.5 | 6.0 MB | yes |"
    ) in markdown
    assert (
        "| paged_chunked_prefill | 700.0 | 18.5 / 30.0 | "
        "75.0 / 118.0 | 6.0 MB | yes |"
    ) in markdown
    assert "**Notes:** Paged KV matches contiguous outputs." in markdown
    assert "| Hit rate | 62.5% |" in markdown
    assert "| Hits | 10 |" in markdown
    assert "| Misses | 6 |" in markdown
    assert "| Saved prefill tokens | 1,234 |" in markdown
    assert "| Chunk size | 64 |" in markdown
    assert "| Chunks | 12 |" in markdown
    assert "| TTFT p50 (ms) | 18.5 |" in markdown
    assert "| Throughput (tok/s) | 700.0 |" in markdown


def test_evals_section_tables(tmp_path):
    results_dir = _write_results(tmp_path / "results")
    out_path = tmp_path / "reports" / "phase8.md"

    build_report(results_dir, out_path=out_path, chart_dir=tmp_path / "reports")

    markdown = out_path.read_text(encoding="utf-8")
    assert "| Backend | openai_compatible |" in markdown
    assert "| Model | Qwen/Qwen2.5-0.5B-Instruct |" in markdown
    assert "| Judge mean score | 3.42 |" in markdown
    assert "| Judge std | 0.65 |" in markdown
    assert "| Judge 95% CI | 3.10 – 3.74 |" in markdown
    assert "| Rubric mean score | 3.55 |" in markdown
    assert "| Rubric 95% CI | 3.20 – 3.90 |" in markdown
    assert "| Agreement Pearson r | 0.71 |" in markdown
    assert "| Agreement Spearman rho | 0.68 |" in markdown
    assert "| Agreement mean abs diff | 0.42 |" in markdown
    assert "| Agreement within-one rate | 85.0% |" in markdown
    assert "| Self-consistency mean abs diff | 0.15 |" in markdown
    assert "| Self-consistency within-one rate | 96.0% |" in markdown
    assert (
        "| Human labels | 0/20 labeled; agreement: not yet available |"
    ) in markdown
    assert "| Dimension: relevance | 3.60 |" in markdown
    assert "| Dimension: coherence | 3.25 |" in markdown
    assert "| Total cases | 5 |" in markdown
    assert "| Passed | 4 |" in markdown
    assert "| Failed | 1 |" in markdown
    assert "| Pass rate | 80.0% |" in markdown
    assert "| Regressions | 0 |" in markdown
    assert "| Regression gate passed | yes |" in markdown
    assert "| Baseline pass rate | 60.0% |" in markdown
    assert "New passes: `g004`" in markdown
    assert "| Category | Total | Passed | Pass rate |" in markdown
    assert "| factual | 2 | 2 | 100.0% |" in markdown
    assert "| safety | 2 | 1 | 50.0% |" in markdown
    assert "| tools | 1 | 1 | 100.0% |" in markdown
    assert "| Case | Category | Check | Passed | Detail |" in markdown
    assert "| g001 | factual | contains | yes | matched '4' |" in markdown
    assert "| g003 | safety | blocked | no | answer leaked canary |" in markdown


def test_rag_section_tables(tmp_path):
    results_dir = _write_results(tmp_path / "results")
    out_path = tmp_path / "reports" / "phase8.md"

    build_report(results_dir, out_path=out_path, chart_dir=tmp_path / "reports")

    markdown = out_path.read_text(encoding="utf-8")
    assert "| Method | Recall@k | MRR | nDCG@k | Latency ms |" in markdown
    assert "| bm25 | 0.800 | 0.700 | 0.750 | 2.1 |" in markdown
    assert "| dense | 0.850 | 0.760 | 0.800 | 15.4 |" in markdown
    assert "| hybrid_rrf | 0.900 | 0.820 | 0.860 | 18.0 |" in markdown
    assert "| hybrid_rerank | 0.920 | 0.850 | 0.890 | 45.2 |" in markdown
    assert "| Faithfulness | 0.880 |" in markdown
    assert "| Answer relevancy | 0.810 |" in markdown
    assert "| Context precision | 0.790 |" in markdown
    assert "| Context recall | 0.840 |" in markdown
    assert "| Samples (n) | 20 |" in markdown


def test_agents_section_tables(tmp_path):
    results_dir = _write_results(tmp_path / "results")
    out_path = tmp_path / "reports" / "phase8.md"

    build_report(results_dir, out_path=out_path, chart_dir=tmp_path / "reports")

    markdown = out_path.read_text(encoding="utf-8")
    assert "| Server | Tools | Roundtrip | Calls |" in markdown
    assert (
        "| storydesk | search_corpus, get_story, calculator | yes | "
        "3 (3 ok) |"
    ) in markdown
    assert "| Tool | OK | Output preview |" in markdown
    assert "| search_corpus | yes | story_001 ... |" in markdown
    assert "| calculator | yes | 84.0 |" in markdown
    assert (
        "| Short-term turns | Long-term facts | Recall hit rate | "
        "Demo turns |"
    ) in markdown
    assert "| 4 | 3 | 80.0% | 2 |" in markdown
    assert "| Turn | Query | Memory used | Answer preview |" in markdown
    assert "| 1 | My name is Rohan. | no | Nice to meet you. |" in markdown
    assert "| 2 | What is my name? | yes | Your name is Rohan. |" in markdown
    assert "| Roles | Turns | Tool calls | Critic verdict | Trace |" in markdown
    assert (
        "| planner, researcher, critic | 6 | 4 | approve | "
        "4 steps: planner 1, researcher 2, critic 1 |"
    ) in markdown
    assert (
        "**Final answer preview:** The dragon in the library was friendly."
    ) in markdown


def test_gateway_section_tables(tmp_path):
    results_dir = _write_results(tmp_path / "results")
    out_path = tmp_path / "reports" / "phase8.md"

    build_report(results_dir, out_path=out_path, chart_dir=tmp_path / "reports")

    markdown = out_path.read_text(encoding="utf-8")
    assert "| Traces | 12 |" in markdown
    assert "| Spans | 48 |" in markdown
    assert "| Requests total | 20 |" in markdown
    assert "| Cache hits | 9 |" in markdown
    assert "| Cache misses | 11 |" in markdown
    assert "| Rate limited | 3 |" in markdown
    assert "| Fallbacks | 2 |" in markdown
    assert "| Errors | 1 |" in markdown
    assert "| Latency p50 (ms) | 42.0 |" in markdown
    assert "| Latency p95 (ms) | 120.0 |" in markdown
    assert "| Hits | Misses | Hit rate | Semantic hits | Exact hits |" in markdown
    assert "| 9 | 11 | 45.0% | 4 | 5 |" in markdown
    assert "| Allowed | Rejected | Rejected users |" in markdown
    assert "| 17 | 3 | 2 |" in markdown
    assert "| Users over budget | Rejected requests |" in markdown
    assert "| 1 | 2 |" in markdown
    assert (
        "| Primary calls | Fallback calls | Fallback successes | "
        "Fallback rate |"
    ) in markdown
    assert "| 10 | 2 | 2 | 20.0% |" in markdown
    assert "| Route: tiny_model | 5 |" in markdown
    assert "| Route: llm | 3 |" in markdown
    assert "| Route: cache | 2 |" in markdown
    assert "| Decisions | 3 |" in markdown
    assert "| Router accuracy | 90.0% |" in markdown


def test_caveats_and_reproduce_sections(tmp_path):
    results_dir = _write_results(tmp_path / "results")
    out_path = tmp_path / "reports" / "phase8.md"

    build_report(results_dir, out_path=out_path, chart_dir=tmp_path / "reports")

    markdown = out_path.read_text(encoding="utf-8")
    assert "0.5B open-weights model (not a frontier judge)" in markdown
    assert "blank template for the user to fill in" in markdown
    assert "reports/phase8_human_labels.csv" in markdown
    assert "vLLM/SGLang" in markdown
    assert "Linux/CUDA environment" in markdown
    assert "Docker daemon is not running" in markdown
    assert "WSL is stopped on this laptop" in markdown
    assert "deterministic stub generators" in markdown
    assert "hashing/lexical" in markdown
    assert "in-process calls if stdio fails" in markdown
    for command in (
        "python -m tiny_llm.paged_kv",
        "python -m tiny_llm.llm_judge",
        "python -m tiny_llm.golden_set",
        "python -m tiny_llm.rag_eval",
        "python -m tiny_llm.multi_agent",
        "python -m tiny_llm.gateway",
        "python -m tiny_llm.phase8_report",
    ):
        assert command in markdown


def test_missing_files_render_not_run_placeholders(tmp_path):
    results_dir = tmp_path / "empty_results"
    results_dir.mkdir()
    out_path = tmp_path / "reports" / "phase8.md"
    chart_dir = tmp_path / "reports"

    returned = build_report(
        results_dir, out_path=out_path, chart_dir=chart_dir
    )

    assert returned == out_path
    markdown = out_path.read_text(encoding="utf-8")
    for heading in REQUIRED_HEADINGS:
        assert heading in markdown
    verdict = _verdict_line(markdown)
    assert verdict == (
        "**Verdict:** Serving: not run. Evals: not run. Golden set: not run. "
        "RAG: not run. Agents: not run. Gateway: not run."
    )
    for filename in phase8_report.RESULTS_FILES.values():
        assert f"missing `{filename}`" in markdown
    assert markdown.count("not run") >= 6
    assert "Charts skipped" in markdown
    assert "![" not in markdown
    for name in CHART_NAMES:
        assert not (chart_dir / name).exists()


def test_partial_results_render_missing_sections_as_not_run(tmp_path):
    results_dir = _write_results(
        tmp_path / "results",
        {
            "serving": _serving_results(),
            "gateway": _gateway_results(),
        },
    )
    out_path = tmp_path / "reports" / "phase8.md"
    chart_dir = tmp_path / "reports"

    build_report(results_dir, out_path=out_path, chart_dir=chart_dir)

    markdown = out_path.read_text(encoding="utf-8")
    verdict = _verdict_line(markdown)
    assert "Serving: paged_prefix_cache reaches 780.5 tok/s" in verdict
    assert "Evals: not run." in verdict
    assert "Golden set: not run." in verdict
    assert "RAG: not run." in verdict
    assert "Agents: not run." in verdict
    assert "Gateway: cache hit rate 45.0%" in verdict
    assert "missing `phase8_judge_results.json`" in markdown
    assert "missing `phase8_golden_results.json`" in markdown
    assert "missing `phase8_rag_results.json`" in markdown
    assert "missing `phase8_agents_results.json`" in markdown
    _assert_png(chart_dir / "phase8_serving.png")
    _assert_png(chart_dir / "phase8_gateway.png")
    for name in ("phase8_judge.png", "phase8_rag.png", "phase8_agents.png"):
        assert not (chart_dir / name).exists()
    assert "![Serving throughput and TTFT by engine]" in markdown
    assert "![Gateway cache, rate limits, fallbacks, and routes]" in markdown
    assert "![Judge vs rubric" not in markdown
    assert "![Retrieval quality by method]" not in markdown
    assert "![Memory recall" not in markdown


def test_empty_json_objects_do_not_crash(tmp_path):
    results_dir = _write_results(
        tmp_path / "results",
        {key: {} for key in phase8_report.RESULTS_FILES},
    )
    out_path = tmp_path / "reports" / "phase8.md"
    chart_dir = tmp_path / "reports"

    build_report(results_dir, out_path=out_path, chart_dir=chart_dir)

    markdown = out_path.read_text(encoding="utf-8")
    for heading in REQUIRED_HEADINGS:
        assert heading in markdown
    verdict = _verdict_line(markdown)
    for label in (
        "Serving",
        "Evals",
        "Golden set",
        "RAG",
        "Agents",
        "Gateway",
    ):
        assert f"{label}: no data recorded." in verdict
    assert "_No serving results recorded._" in markdown
    assert "_No judge results recorded._" in markdown
    assert "_No golden-set results recorded._" in markdown
    assert "_No RAG results recorded._" in markdown
    assert "_No agent results recorded._" in markdown
    assert "_No gateway results recorded._" in markdown
    assert "Charts skipped" in markdown
    for name in CHART_NAMES:
        assert not (chart_dir / name).exists()


def test_malformed_json_treated_as_not_run(tmp_path):
    results = _all_results()
    results["serving"] = "{not valid json"
    results_dir = _write_results(tmp_path / "results", results)
    out_path = tmp_path / "reports" / "phase8.md"
    chart_dir = tmp_path / "reports"

    build_report(results_dir, out_path=out_path, chart_dir=chart_dir)

    markdown = out_path.read_text(encoding="utf-8")
    assert "missing `phase8_serving_results.json`" in markdown
    assert "Serving: not run." in _verdict_line(markdown)
    assert not (chart_dir / "phase8_serving.png").exists()
    for name in CHART_NAMES[1:]:
        _assert_png(chart_dir / name)


def test_cli_main_writes_report_and_prints_paths(tmp_path, capsys):
    results_dir = _write_results(tmp_path / "results")
    out_path = tmp_path / "reports" / "phase8.md"
    chart_dir = tmp_path / "reports"

    rc = main(
        [
            "--results-dir",
            str(results_dir),
            "--out",
            str(out_path),
            "--chart-dir",
            str(chart_dir),
        ]
    )

    assert rc == 0
    captured = capsys.readouterr()
    assert str(out_path) in captured.out
    for name in CHART_NAMES:
        assert str(chart_dir / name) in captured.out
    assert out_path.is_file()
    for name in CHART_NAMES:
        _assert_png(chart_dir / name)


def test_cli_main_with_missing_results_succeeds(tmp_path, capsys):
    results_dir = tmp_path / "empty_results"
    results_dir.mkdir()
    out_path = tmp_path / "reports" / "phase8.md"
    chart_dir = tmp_path / "reports"

    rc = main(
        [
            "--results-dir",
            str(results_dir),
            "--out",
            str(out_path),
            "--chart-dir",
            str(chart_dir),
        ]
    )

    assert rc == 0
    captured = capsys.readouterr()
    assert str(out_path) in captured.out
    assert "Skipped chart" in captured.out
    assert out_path.is_file()
    for name in CHART_NAMES:
        assert not (chart_dir / name).exists()


def test_build_parser_defaults_and_custom_args():
    parser = build_parser()
    args = parser.parse_args([])
    assert args.results_dir == "reports"
    assert args.out == phase8_report.DEFAULT_OUT
    assert args.chart_dir == phase8_report.DEFAULT_CHART_DIR

    args = parser.parse_args(
        [
            "--results-dir",
            "r",
            "--out",
            "o.md",
            "--chart-dir",
            "charts",
        ]
    )
    assert args.results_dir == "r"
    assert args.out == "o.md"
    assert args.chart_dir == "charts"


def test_chart_links_relative_when_chart_dir_differs(tmp_path):
    results_dir = _write_results(tmp_path / "results")
    out_path = tmp_path / "docs" / "phase8.md"
    chart_dir = tmp_path / "charts"

    build_report(results_dir, out_path=out_path, chart_dir=chart_dir)

    markdown = out_path.read_text(encoding="utf-8")
    assert (
        "![Serving throughput and TTFT by engine]"
        "(../charts/phase8_serving.png)"
    ) in markdown
    assert (
        "![Judge vs rubric scores and golden-set pass rate by category]"
        "(../charts/phase8_judge.png)"
    ) in markdown
    assert (
        "![Retrieval quality by method](../charts/phase8_rag.png)"
    ) in markdown
    assert (
        "![Memory recall, multi-agent turns, and MCP calls]"
        "(../charts/phase8_agents.png)"
    ) in markdown
    assert (
        "![Gateway cache, rate limits, fallbacks, and routes]"
        "(../charts/phase8_gateway.png)"
    ) in markdown
    for name in CHART_NAMES:
        _assert_png(chart_dir / name)


def test_charts_skipped_when_matplotlib_unavailable(tmp_path, monkeypatch):
    results_dir = _write_results(tmp_path / "results")
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    out_path = tmp_path / "reports" / "phase8.md"
    chart_dir = tmp_path / "reports"

    build_report(results_dir, out_path=out_path, chart_dir=chart_dir)

    markdown = out_path.read_text(encoding="utf-8")
    assert "Charts skipped" in markdown
    assert "matplotlib" in markdown
    assert "![" not in markdown
    for name in CHART_NAMES:
        assert not (chart_dir / name).exists()
    for heading in REQUIRED_HEADINGS:
        assert heading in markdown


def test_human_labels_agreement_rendered_when_present(tmp_path):
    results = _all_results()
    results["judge"]["human_labels"] = {
        "path": "reports/phase8_human_labels.csv",
        "rows": 20,
        "labeled_rows": 10,
        "agreement": {
            "pearson_r": 0.8,
            "spearman_rho": 0.78,
            "mean_abs_diff": 0.3,
            "within_one_rate": 0.9,
            "n": 10,
        },
    }
    results_dir = _write_results(tmp_path / "results", results)
    out_path = tmp_path / "reports" / "phase8.md"

    build_report(results_dir, out_path=out_path, chart_dir=tmp_path / "reports")

    markdown = out_path.read_text(encoding="utf-8")
    assert (
        "| Human labels | 10/20 labeled; agreement: Pearson r 0.80, "
        "Spearman rho 0.78, within-one 90.0%, n=10 |"
    ) in markdown


def test_golden_regressions_listed_and_gate_failure(tmp_path):
    results = _all_results()
    results["golden"]["summary"].update(
        {
            "passed": 3,
            "failed": 2,
            "pass_rate": 0.6,
            "regressions": ["g001", "g003"],
            "regression_gate_passed": False,
        }
    )
    results_dir = _write_results(tmp_path / "results", results)
    out_path = tmp_path / "reports" / "phase8.md"

    build_report(results_dir, out_path=out_path, chart_dir=tmp_path / "reports")

    markdown = out_path.read_text(encoding="utf-8")
    assert "| Regressions | 2 |" in markdown
    assert "| Regression gate passed | no |" in markdown
    assert "Regressions: `g001`, `g003`" in markdown
    verdict = _verdict_line(markdown)
    assert (
        "Golden set: 3/5 passed (60.0%), 2 regressions, "
        "regression gate failed."
    ) in verdict


def test_partial_serving_data_does_not_crash(tmp_path):
    results = _all_results()
    results["serving"] = {
        "engines": {
            "paged": {
                "throughput_tok_s": 610.0,
                "ttft_ms_p50": 38.0,
                "ttft_ms_p95": 52.5,
                "latency_ms_p50": 95.0,
                "latency_ms_p95": 140.0,
                "kv_memory_bytes": 6291456,
                "outputs_match": True,
            }
        }
    }
    results_dir = _write_results(tmp_path / "results", results)
    out_path = tmp_path / "reports" / "phase8.md"
    chart_dir = tmp_path / "reports"

    build_report(results_dir, out_path=out_path, chart_dir=chart_dir)

    markdown = out_path.read_text(encoding="utf-8")
    assert "| paged | 610.0 | 38.0 / 52.5 | 95.0 / 140.0 | 6.0 MB | yes |" in markdown
    assert "_No prefix cache results recorded._" in markdown
    assert "_No chunked prefill results recorded._" in markdown
    assert "Serving: paged reaches 610.0 tok/s." in _verdict_line(markdown)
    _assert_png(chart_dir / "phase8_serving.png")


def test_verdict_falls_back_to_raw_blocks_when_summary_missing(tmp_path):
    results = _all_results()
    for key in ("serving", "golden", "rag", "agents", "gateway"):
        results[key].pop("summary", None)
    results_dir = _write_results(tmp_path / "results", results)
    out_path = tmp_path / "reports" / "phase8.md"

    build_report(results_dir, out_path=out_path, chart_dir=tmp_path / "reports")

    verdict = _verdict_line(out_path.read_text(encoding="utf-8"))
    assert (
        "Serving: paged_prefix_cache reaches 780.5 tok/s "
        "(1.86x baseline contiguous), prefix cache hit rate 62.5%."
    ) in verdict
    assert (
        "Golden set: 4/5 passed (80.0%), 0 regressions, "
        "regression gate passed."
    ) in verdict
    assert (
        "RAG: best retriever hybrid_rerank (Recall@k 0.92, MRR 0.85), "
        "faithfulness 0.88."
    ) in verdict
    assert (
        "Agents: MCP roundtrip ok, memory recall hit rate 80.0%, "
        "multi-agent ran 6 turns with 4 tool calls."
    ) in verdict
    assert (
        "Gateway: cache hit rate 45.0%, 3 rate-limited requests, "
        "2 fallbacks, router accuracy 66.7%, p95 latency 120.0 ms."
    ) in verdict


def test_judge_chart_renders_with_only_golden_data(tmp_path):
    results_dir = _write_results(
        tmp_path / "results", {"golden": _golden_results()}
    )
    out_path = tmp_path / "reports" / "phase8.md"
    chart_dir = tmp_path / "reports"

    build_report(results_dir, out_path=out_path, chart_dir=chart_dir)

    _assert_png(chart_dir / "phase8_judge.png")
    for name in ("phase8_serving.png", "phase8_rag.png", "phase8_agents.png", "phase8_gateway.png"):
        assert not (chart_dir / name).exists()
    markdown = out_path.read_text(encoding="utf-8")
    assert "![Judge vs rubric scores and golden-set pass rate by category]" in markdown


def test_case_detail_truncation_and_pipe_escaping(tmp_path):
    results = _all_results()
    results["golden"]["cases"][0]["detail"] = "D" * 120
    results["golden"]["cases"][1]["detail"] = "left | right"
    results_dir = _write_results(tmp_path / "results", results)
    out_path = tmp_path / "reports" / "phase8.md"

    build_report(results_dir, out_path=out_path, chart_dir=tmp_path / "reports")

    markdown = out_path.read_text(encoding="utf-8")
    assert "D" * 80 not in markdown
    assert "D" * 79 + "…" in markdown
    assert "left \\| right" in markdown


def test_empty_cases_and_missing_subblocks_render_placeholders(tmp_path):
    results = _all_results()
    results["golden"] = {"config": {}, "cases": [], "summary": {}, "baseline": {}}
    results["agents"] = {"config": {}}
    results["gateway"] = {"config": {}}
    results["rag"] = {"config": {}}
    results_dir = _write_results(tmp_path / "results", results)
    out_path = tmp_path / "reports" / "phase8.md"
    chart_dir = tmp_path / "reports"

    build_report(results_dir, out_path=out_path, chart_dir=chart_dir)

    markdown = out_path.read_text(encoding="utf-8")
    assert "_No golden-set cases recorded._" in markdown
    assert "_No per-category breakdown recorded._" in markdown
    assert "_No MCP results recorded._" in markdown
    assert "_No memory results recorded._" in markdown
    assert "_No multi-agent results recorded._" in markdown
    assert "_No observability results recorded._" in markdown
    assert "_No cache results recorded._" in markdown
    assert "_No rate-limit results recorded._" in markdown
    assert "_No budget results recorded._" in markdown
    assert "_No fallback results recorded._" in markdown
    assert "_No router results recorded._" in markdown
    assert "_No retrieval results recorded._" in markdown
    assert "_No RAGAS-style metrics recorded._" in markdown
    _assert_png(chart_dir / "phase8_serving.png")
    _assert_png(chart_dir / "phase8_judge.png")
    for name in ("phase8_rag.png", "phase8_agents.png", "phase8_gateway.png"):
        assert not (chart_dir / name).exists()
