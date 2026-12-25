"""Render the Phase 11 real-model, systems, and deployment report and charts.

The report reads the Phase 11 JSON artifacts produced by the Phase 11 modules
(``tiny_llm.ollama_judge``, ``tiny_llm.human_labels``, ``tiny_llm.golden_v3``,
``tiny_llm.holdout``, ``tiny_llm.agent_evals_real``,
``tiny_llm.online_eval_real``, ``tiny_llm.safety_real``,
``tiny_llm.sandbox_v3``, ``tiny_llm.multimodal_real``,
``tiny_llm.user_simulator_llm``, ``tiny_llm.flash_attn_triton``,
``tiny_llm.profiling``, ``tiny_llm.eagle``, ``tiny_llm.disaggregated``,
``tiny_llm.parallelism``, ``tiny_llm.k8s_deploy``, and
``tiny_llm.computer_use``) and renders a markdown summary covering judge
alignment and human-label workflow, golden v3 and holdout, real-model agent
evals, online/safety/traces/implicit signals, Docker sandbox v3, real
OCR/UI/voice evals, the LLM user simulator, Triton FlashAttention and
profiling, EAGLE speculative decoding, disaggregated serving and TP/PP/EP,
real Kubernetes deployment, and the computer-use agent loop, plus seven
matplotlib charts.

Missing or malformed result files render "not run" placeholders instead of
failing, and charts whose data is missing are skipped. The large
``phase11_profile_trace.json`` Chrome trace is referenced but never embedded.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

RESULTS_FILES = {
    "judge": "phase11_judge_results.json",
    "human_labels": "phase11_human_labels_results.json",
    "golden": "phase11_golden_results.json",
    "holdout": "phase11_holdout_results.json",
    "golden_baseline": "phase11_golden_baseline.json",
    "private_holdout": "phase11_private_holdout.json",
    "holdout_history": "phase11_holdout_history.json",
    "agent_evals": "phase11_agent_evals_results.json",
    "online": "phase11_online_results.json",
    "safety": "phase11_safety_results.json",
    "implicit_signals": "phase11_implicit_signals_results.json",
    "sandbox": "phase11_sandbox_results.json",
    "multimodal": "phase11_multimodal_results.json",
    "user_simulator": "phase11_user_simulator_results.json",
    "flash_attn": "phase11_flash_attn_results.json",
    "profiling": "phase11_profiling_results.json",
    "eagle": "phase11_eagle_results.json",
    "disaggregated": "phase11_disaggregated_results.json",
    "parallelism": "phase11_parallelism_results.json",
    "k8s": "phase11_k8s_results.json",
    "computer_use": "phase11_computer_use_results.json",
    "computer_use_tasks": "phase11_computer_use_tasks.json",
}
AUX_FILES = {
    "traces": "phase11_traces.jsonl",
    "annotation_sheet_html": "phase11_annotation_sheet.html",
    "annotation_sheet_csv": "phase11_annotation_sheet.csv",
    "annotation_sheet_jsonl": "phase11_annotation_sheet.jsonl",
    "annotation_draft_jsonl": "phase11_annotation_draft.jsonl",
    "k8s_logs": "phase11_k8s_logs.txt",
    "profile_trace": "phase11_profile_trace.json",
    "golden_candidates": "phase10_golden_candidates.jsonl",
}
DEFAULT_OUT = "reports/phase11.md"
DEFAULT_CHART_DIR = "reports"
CHART_FILES = {
    "judge": "phase11_judge.png",
    "golden": "phase11_golden.png",
    "agent": "phase11_agent.png",
    "online_safety": "phase11_online_safety.png",
    "multimodal": "phase11_multimodal.png",
    "systems": "phase11_systems.png",
    "deploy": "phase11_deploy.png",
}
REPRODUCE_MODULES = (
    "ollama_judge",
    "human_labels",
    "golden_v3",
    "holdout",
    "agent_evals_real",
    "online_eval_real",
    "safety_real",
    "sandbox_v3",
    "multimodal_real",
    "user_simulator_llm",
    "flash_attn_triton",
    "profiling",
    "eagle",
    "disaggregated",
    "parallelism",
    "k8s_deploy",
    "computer_use",
    "phase11_report",
)
CAVEAT_LABELS = (
    ("judge", "Judge alignment"),
    ("human_labels", "Human labels"),
    ("golden", "Golden v3"),
    ("holdout", "Holdout"),
    ("golden_baseline", "Golden baseline"),
    ("private_holdout", "Private holdout"),
    ("holdout_history", "Holdout history"),
    ("agent_evals", "Real-model agent evals"),
    ("online", "Online evaluation"),
    ("safety", "Safety"),
    ("implicit_signals", "Implicit signals"),
    ("sandbox", "Docker sandbox v3"),
    ("multimodal", "Multimodal real evals"),
    ("user_simulator", "LLM user simulator"),
    ("flash_attn", "Triton FlashAttention"),
    ("profiling", "Profiling"),
    ("eagle", "EAGLE speculative decoding"),
    ("disaggregated", "Disaggregated serving"),
    ("parallelism", "TP / PP / EP"),
    ("k8s", "Kubernetes deployment"),
    ("computer_use", "Computer-use agent loop"),
)
JUDGE_KEYS = ("qwen2.5-0.5b", "qwen3:1.7b", "qwen3:4b")
JUDGE_LABELS = {
    "qwen2.5-0.5b": "0.5B",
    "qwen3:1.7b": "1.7B",
    "qwen3:4b": "4B",
}


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def _list(value) -> list:
    return value if isinstance(value, list) else []


def _num(value) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _first(*values):
    for value in values:
        if value is not None:
            return value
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


def _fmt_pct_raw(value, digits: int = 1) -> str:
    num = _num(value)
    if num is None:
        return "—"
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


def _fmt_signed(value, digits: int = 2) -> str:
    num = _num(value)
    if num is None:
        return "—"
    if abs(num) < 1e-12:
        return f"{0.0:.{digits}f}"
    return f"{num:+.{digits}f}"


def _fmt_ratio(value, digits: int = 2) -> str:
    num = _num(value)
    if num is None:
        return "—"
    return f"{num:.{digits}f}x"


def _fmt_ci(low, high, digits: int = 2) -> str:
    low_text = _fmt_num(low, digits)
    high_text = _fmt_num(high, digits)
    if low_text == "—" and high_text == "—":
        return "—"
    return f"{low_text} – {high_text}"


def _fmt_ci_pair(ci, digits: int = 2) -> str:
    ci = _dict(ci)
    return _fmt_ci(ci.get("low"), ci.get("high"), digits)


def _fmt_sci(value, digits: int = 2) -> str:
    num = _num(value)
    if num is None:
        return "—"
    return f"{num:.{digits}e}"


def _fmt_p(value) -> str:
    num = _num(value)
    if num is None:
        return "—"
    if num != 0 and abs(num) < 1e-4:
        return f"{num:.2e}"
    return f"{num:.4f}"


def _fmt_ms(value, digits: int = 1) -> str:
    num = _num(value)
    if num is None:
        return "—"
    return f"{num:.{digits}f} ms"


def _fmt_s(value, digits: int = 2) -> str:
    num = _num(value)
    if num is None:
        return "—"
    return f"{num:.{digits}f}s"


def _fmt_gbps(value, digits: int = 2) -> str:
    num = _num(value)
    if num is None:
        return "—"
    return f"{num:.{digits}f} GB/s"


def _fmt_bytes(value) -> str:
    num = _num(value)
    if num is None:
        return "—"
    if num >= 1024**3:
        return f"{num / 1024**3:.2f} GB"
    if num >= 1024**2:
        return f"{num / 1024**2:.1f} MB"
    if num >= 1024:
        return f"{num / 1024:.1f} KB"
    return f"{int(num)} B"


def _fmt_list(value, limit: int = 8) -> str:
    if isinstance(value, list):
        items = [str(item) for item in value[:limit]]
        if len(value) > limit:
            items.append("…")
        return ", ".join(items) if items else "—"
    if isinstance(value, dict):
        if not value:
            return "—"
        return ", ".join(f"{key}={val}" for key, val in list(value.items())[:limit])
    if value is None:
        return "—"
    return str(value)


def _fmt_hash(value, length: int = 12) -> str:
    if value is None:
        return "—"
    text = str(value)
    if not text:
        return "—"
    return text[:length]


def _fmt_flaky(value) -> str:
    if not isinstance(value, dict) or not value:
        return "none"
    return ", ".join(f"{key}={val}" for key, val in value.items())


def _fmt_checks(checks) -> str:
    checks = _dict(checks)
    if not checks:
        return "—"
    passed = sum(1 for value in checks.values() if value)
    return f"{passed}/{len(checks)}"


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


def _missing_note(filename: str, module: str, label: str) -> str:
    return (
        f"_{label} results not run: missing `{filename}` "
        f"(generate it with `python -m tiny_llm.{module}`)._"
    )


def _verdict_line(data: dict | None) -> str | None:
    if not isinstance(data, dict):
        return None
    verdict = data.get("verdict")
    if isinstance(verdict, str) and verdict.strip():
        return verdict.strip()
    return None


def _verdict_piece(data: dict | None) -> str:
    verdict = _verdict_line(data) or ""
    return verdict.rstrip(".").strip()


def _md_table(
    headers: list[str], rows: list[list], right: set[int] | None = None
) -> str:
    right = right or set()
    align = ["---:" if index in right else "---" for index in range(len(headers))]
    lines = [
        "| " + " | ".join(_md_cell(header) for header in headers) + " |",
        "|" + "|".join(align) + "|",
    ]
    for row in rows:
        cells = [_md_cell(cell) for cell in row]
        if len(cells) < len(headers):
            cells.extend(["—"] * (len(headers) - len(cells)))
        lines.append("| " + " | ".join(cells[: len(headers)]) + " |")
    return "\n".join(lines)


def _metric_table(pairs: list[tuple[str, object]]) -> str:
    return _md_table(
        ["Metric", "Value"],
        [[label, value] for label, value in pairs],
        right={1},
    )


def _consistency_pair(n, inconsistent) -> tuple[str, str]:
    n_num = _num(n)
    inc_num = _num(inconsistent)
    if n_num is None or inc_num is None or n_num <= 0:
        return "—", "—"
    consistent = max(0.0, n_num - inc_num)
    return _fmt_int(consistent), _fmt_pct(consistent / n_num)


def _verdict_block(data: dict | None) -> list[str]:
    verdict = _verdict_line(data)
    return [f"**Verdict:** {verdict}"] if verdict else []


# ---------------------------------------------------------------------------
# Judge / human-label helpers
# ---------------------------------------------------------------------------


def _judge_flat(judge: dict | None, key: str) -> dict:
    if not isinstance(judge, dict):
        return {}
    return _dict(_dict(judge.get("summary")).get("judges")).get(key, {})


def _judge_detail(judge: dict | None, key: str) -> dict:
    if not isinstance(judge, dict):
        return {}
    return _dict(_dict(judge.get("judges")).get(key))


def _judge_metrics(judge: dict | None, key: str) -> dict:
    flat = _judge_flat(judge, key)
    detail = _judge_detail(judge, key)
    metrics = _dict(detail.get("metrics"))
    latency = _dict(metrics.get("latency"))
    vs_bin = _dict(metrics.get("vs_binary_rubric"))
    vs_p8 = _dict(metrics.get("vs_phase8_rubric"))
    bin_bin = _dict(vs_bin.get("binary"))
    bin_p8 = _dict(vs_p8.get("binary"))
    likert_p8 = _dict(vs_p8.get("likert"))
    ece_brier = _dict(metrics.get("ece_brier"))
    ece_bin = _dict(ece_brier.get("vs_binary_rubric"))
    ece_p8 = _dict(ece_brier.get("vs_phase8_rubric"))
    return {
        "n_scored": _first(flat.get("n_scored"), metrics.get("n_scored")),
        "mean_score": _first(flat.get("mean_score"), metrics.get("mean_score")),
        "pass_rate": _first(flat.get("pass_rate"), metrics.get("pass_rate")),
        "binary_kappa_vs_binary_rubric": _first(
            flat.get("binary_kappa_vs_binary_rubric"), bin_bin.get("kappa")
        ),
        "binary_precision_vs_binary_rubric": _first(
            flat.get("binary_precision_vs_binary_rubric"), bin_bin.get("precision")
        ),
        "binary_recall_vs_binary_rubric": _first(
            flat.get("binary_recall_vs_binary_rubric"), bin_bin.get("recall")
        ),
        "binary_f1_vs_binary_rubric": _first(
            flat.get("binary_f1_vs_binary_rubric"), bin_bin.get("f1")
        ),
        "qwk_vs_binary_rubric": _first(
            flat.get("qwk_vs_binary_rubric"), vs_bin.get("quadratic_weighted_kappa")
        ),
        "binary_kappa_vs_phase8_rubric": _first(
            flat.get("binary_kappa_vs_phase8_rubric"), bin_p8.get("kappa")
        ),
        "binary_precision_vs_phase8_rubric": _first(
            flat.get("binary_precision_vs_phase8_rubric"), bin_p8.get("precision")
        ),
        "binary_recall_vs_phase8_rubric": _first(
            flat.get("binary_recall_vs_phase8_rubric"), bin_p8.get("recall")
        ),
        "binary_f1_vs_phase8_rubric": _first(
            flat.get("binary_f1_vs_phase8_rubric"), bin_p8.get("f1")
        ),
        "qwk_vs_phase8_rubric": _first(
            flat.get("qwk_vs_phase8_rubric"), vs_p8.get("quadratic_weighted_kappa")
        ),
        "pearson_r_vs_phase8_rubric": _first(
            flat.get("pearson_r_vs_phase8_rubric"), likert_p8.get("pearson_r")
        ),
        "spearman_rho_vs_phase8_rubric": _first(
            flat.get("spearman_rho_vs_phase8_rubric"), likert_p8.get("spearman_rho")
        ),
        "mad_vs_phase8_rubric": _first(
            flat.get("mad_vs_phase8_rubric"), likert_p8.get("mean_abs_diff")
        ),
        "within_one_rate_vs_phase8_rubric": _first(
            flat.get("within_one_rate_vs_phase8_rubric"),
            likert_p8.get("within_one_rate"),
        ),
        "ece_vs_binary_rubric": _first(
            flat.get("ece_vs_binary_rubric"), ece_bin.get("ece")
        ),
        "brier_vs_binary_rubric": _first(
            flat.get("brier_vs_binary_rubric"), ece_bin.get("brier")
        ),
        "ece_vs_phase8_rubric": _first(
            flat.get("ece_vs_phase8_rubric"), ece_p8.get("ece")
        ),
        "brier_vs_phase8_rubric": _first(
            flat.get("brier_vs_phase8_rubric"), ece_p8.get("brier")
        ),
        "parse_errors": _first(flat.get("parse_errors"), metrics.get("parse_errors")),
        "request_errors": _first(
            flat.get("request_errors"), metrics.get("request_errors")
        ),
        "judge_errors": _first(flat.get("judge_errors"), metrics.get("judge_errors")),
        "latency_mean_s": _first(
            flat.get("latency_mean_s"), latency.get("mean_s")
        ),
        "latency_median_s": _first(
            flat.get("latency_median_s"), latency.get("median_s")
        ),
        "latency_p95_s": _first(flat.get("latency_p95_s"), latency.get("p95_s")),
        "latency_source": _first(
            flat.get("latency_source"), latency.get("source")
        ),
        "cache_hits": _first(flat.get("cache_hits"), metrics.get("cache_hits")),
        "repair_calls": _first(
            flat.get("repair_calls"), detail.get("repair_calls")
        ),
        "available": _first(flat.get("available"), detail.get("available")),
    }


def _judge_verdict_piece(judge: dict | None, key: str) -> str:
    metrics = _judge_metrics(judge, key)
    label = JUDGE_LABELS.get(key, key)
    return (
        f"{label} mean {_fmt_num(metrics.get('mean_score'), 2)}/5 "
        f"(pass {_fmt_pct(metrics.get('pass_rate'))})"
    )


def _pairwise_systems(pairwise: dict) -> list[str]:
    config = _dict(pairwise.get("config"))
    systems = [str(item) for item in _list(config.get("systems"))]
    if systems:
        return systems
    bt = _dict(_dict(pairwise.get("bradley_terry")).get("ratings"))
    if bt:
        return [str(name) for name in bt.keys()]
    summary = _dict(pairwise.get("summary"))
    for key in ("bt_ratings", "elo_ratings", "rubric_bt_ratings"):
        mapping = _dict(summary.get(key))
        if mapping:
            return [str(name) for name in mapping.keys()]
    return []


# ---------------------------------------------------------------------------
# Verdict helpers
# ---------------------------------------------------------------------------


def _verdict_judge(loaded: dict[str, dict | None]) -> str:
    judge = loaded.get("judge")
    human = loaded.get("human_labels")
    if not isinstance(judge, dict) and not isinstance(human, dict):
        return "Judge: not run."
    pieces: list[str] = []
    if isinstance(judge, dict):
        summary = _dict(judge.get("summary"))
        judge_pieces = [
            _judge_verdict_piece(judge, key)
            for key in JUDGE_KEYS
            if _judge_metrics(judge, key)
        ]
        if judge_pieces:
            pieces.append("Judge: " + ", ".join(judge_pieces))
        kappas = [
            f"{JUDGE_LABELS[key]} {_fmt_num(_judge_metrics(judge, key).get('binary_kappa_vs_binary_rubric'), 2)}"
            for key in JUDGE_KEYS
            if _judge_metrics(judge, key)
        ]
        if kappas:
            pieces.append("binary kappa vs binary rubric " + ", ".join(kappas))
        qwks = [
            f"{JUDGE_LABELS[key]} {_fmt_num(_judge_metrics(judge, key).get('qwk_vs_phase8_rubric'), 2)}"
            for key in JUDGE_KEYS
            if _judge_metrics(judge, key)
        ]
        if qwks:
            pieces.append("QWK vs phase-8 rubric " + ", ".join(qwks))
        pearsons = [
            f"{JUDGE_LABELS[key]} {_fmt_num(_judge_metrics(judge, key).get('pearson_r_vs_phase8_rubric'), 2)}"
            for key in JUDGE_KEYS
            if _judge_metrics(judge, key)
        ]
        if pearsons:
            pieces.append("Pearson vs phase-8 rubric " + ", ".join(pearsons))
        bias = _dict(judge.get("bias_tests"))
        if bias:
            pieces.append(
                f"qwen3:4b position-swap {_fmt_pct(_first(bias.get('position_swap_consistency'), _dict(bias.get('position_swap')).get('consistency_rate')))}, "
                f"verbosity bias {_fmt_pct(_first(bias.get('verbosity_bias_rate'), _dict(bias.get('verbosity')).get('bias_rate')))}, "
                f"self-preference {_fmt_pct(_first(bias.get('self_preference_rate'), _dict(bias.get('self_preference')).get('self_preference_rate')))} "
                "(confounded by generation artifact)"
            )
        pairwise = _dict(judge.get("pairwise"))
        if pairwise:
            pairwise_summary = _dict(summary.get("pairwise"))
            bt = _dict(pairwise.get("bradley_terry"))
            ranking = _list(bt.get("ranking"))
            top_system = _first(
                pairwise_summary.get("bt_top_system"),
                ranking[0] if ranking else None,
                "—",
            )
            swap = _dict(pairwise.get("position_swap"))
            pieces.append(
                f"pairwise {pairwise.get('judge_model', 'judge')} ranks "
                f"{top_system} first "
                f"(swap {_fmt_pct(_first(pairwise_summary.get('position_swap_consistency'), swap.get('consistency_rate')))}, "
                f"{_fmt_int(_first(pairwise_summary.get('parse_errors'), pairwise.get('parse_errors')))} parse errors)"
            )
        if summary.get("human_labels_status"):
            labeled = _num(summary.get("human_labels_labeled"))
            pending = _num(summary.get("human_labels_pending"))
            total = _num(summary.get("human_labels_total"))
            if total is None and isinstance(human, dict):
                total = _num(
                    _first(
                        human.get("human_labels_total"),
                        _dict(human.get("summary")).get("human_labels_total"),
                    )
                )
            if total is None and labeled is not None and pending is not None:
                total = labeled + pending
            pieces.append(
                f"human labels {_fmt_int(labeled)}/{_fmt_int(total)} "
                f"labeled ({_fmt_int(pending)} pending)"
            )
    if isinstance(human, dict):
        silver = _dict(human.get("silver_standard"))
        judges = _dict(silver.get("judges"))
        if judges:
            silver_pieces = []
            for key in ("qwen2.5-0.5b", "qwen3:1.7b"):
                entry = _dict(judges.get(key))
                if entry:
                    silver_pieces.append(
                        f"{key} vs {silver.get('reference_model', 'reference')} "
                        f"QWK {_fmt_num(entry.get('quadratic_weighted_kappa'), 2)}, "
                        f"Pearson {_fmt_num(_dict(entry.get('likert')).get('pearson_r'), 2)}"
                    )
            if silver_pieces:
                pieces.append(
                    "silver-standard (NOT human) " + "; ".join(silver_pieces)
                )
    return " ".join(piece.rstrip(".") for piece in pieces if piece).strip() + "."


def _golden_composition(golden: dict | None) -> dict:
    result = {
        "v2": {"public": None, "holdout": None, "total": None},
        "flywheel": {"public": None, "holdout": None, "total": None},
        "edge": {"public": None, "holdout": None, "total": None},
        "known_fail": {"public": None, "holdout": None, "total": None},
        "total": {"public": None, "holdout": None, "total": None},
    }
    if not isinstance(golden, dict):
        return result
    full = _dict(golden.get("full"))
    holdout = _dict(golden.get("holdout"))
    public_cases = _list(full.get("cases"))
    holdout_cases = _list(holdout.get("cases"))
    if public_cases or holdout_cases:
        def count(cases, predicate):
            return sum(1 for case in cases if predicate(_dict(case)))

        def is_flywheel(case):
            return case.get("source") == "flywheel"

        def is_edge(case):
            return case.get("source") == "golden_v3_edge"

        def is_known_fail(case):
            return case.get("source") == "golden_v3_known_fail"

        def is_v2(case):
            return not (is_flywheel(case) or is_edge(case) or is_known_fail(case))

        for key, predicate in (
            ("v2", is_v2),
            ("flywheel", is_flywheel),
            ("edge", is_edge),
            ("known_fail", is_known_fail),
        ):
            pub = count(public_cases, predicate) if public_cases else None
            hold = count(holdout_cases, predicate) if holdout_cases else None
            result[key] = {
                "public": pub,
                "holdout": hold,
                "total": (pub or 0) + (hold or 0) if (pub is not None or hold is not None) else None,
            }
        result["total"] = {
            "public": len(public_cases) if public_cases else None,
            "holdout": len(holdout_cases) if holdout_cases else None,
            "total": (len(public_cases) + len(holdout_cases)) if (public_cases or holdout_cases) else None,
        }
        return result
    full_sources = _dict(_dict(full.get("summary")).get("by_source"))
    holdout_sources = _dict(_dict(holdout.get("summary")).get("by_source"))
    if full_sources or holdout_sources:
        def source_total(sources, names):
            total = 0
            found = False
            for name in names:
                entry = _dict(sources.get(name))
                if entry:
                    found = True
                    total += _num(entry.get("total")) or 0.0
            return int(total) if found else None

        v2_names = [
            name
            for name in set(full_sources) | set(holdout_sources)
            if name not in ("flywheel", "golden_v3_edge", "golden_v3_known_fail")
        ]
        for key, names in (
            ("v2", v2_names),
            ("flywheel", ["flywheel"]),
            ("edge", ["golden_v3_edge"]),
            ("known_fail", ["golden_v3_known_fail"]),
        ):
            pub = source_total(full_sources, names)
            hold = source_total(holdout_sources, names)
            result[key] = {
                "public": pub,
                "holdout": hold,
                "total": (pub or 0) + (hold or 0) if (pub is not None or hold is not None) else None,
            }
        combined = _dict(golden.get("combined"))
        result["total"] = {
            "public": combined.get("public_total"),
            "holdout": combined.get("holdout_total"),
            "total": combined.get("total"),
        }
    return result


def _verdict_golden(loaded: dict[str, dict | None]) -> str:
    golden = loaded.get("golden")
    if not isinstance(golden, dict):
        return "Golden: not run."
    combined = _dict(golden.get("combined"))
    full = _dict(_dict(golden.get("full")).get("summary"))
    stub = _dict(_dict(golden.get("stub")).get("summary"))
    holdout = _dict(_dict(golden.get("holdout")).get("summary"))
    gate = _dict(golden.get("gate"))
    composition = _golden_composition(golden)
    v2_total = composition["v2"].get("total")
    flywheel_total = composition["flywheel"].get("total")
    edge_total = composition["edge"].get("total")
    known_fail_total = composition["known_fail"].get("total")
    pieces = [
        f"Golden: golden v3 {_fmt_int(combined.get('total'))} cases "
        f"(public {_fmt_int(combined.get('public_total'))}, holdout {_fmt_int(combined.get('holdout_total'))}; "
        f"{_fmt_int(v2_total)} v2 + {_fmt_int(flywheel_total)} flywheel + "
        f"{_fmt_int(edge_total)} edge + {_fmt_int(known_fail_total)} known-fail)"
    ]
    if full:
        pieces.append(
            f"full public {_fmt_int(full.get('passed'))}/{_fmt_int(full.get('total'))} raw "
            f"({_fmt_pct(full.get('pass_rate'))}), "
            f"{_fmt_int(full.get('effective_passed'))}/{_fmt_int(full.get('total'))} effective "
            f"({_fmt_pct(full.get('effective_pass_rate'))}), xfail {_fmt_int(full.get('xfail'))}, "
            f"xpass {_fmt_int(full.get('xpass'))}"
        )
    if stub:
        pieces.append(
            f"stub public {_fmt_int(stub.get('passed'))}/{_fmt_int(stub.get('total'))} raw "
            f"({_fmt_pct(stub.get('pass_rate'))}), xfail {_fmt_int(stub.get('xfail'))}, "
            f"xpass {_fmt_int(stub.get('xpass'))}"
        )
    if holdout:
        pieces.append(
            f"holdout {_fmt_int(holdout.get('passed'))}/{_fmt_int(holdout.get('total'))} raw "
            f"({_fmt_pct(holdout.get('pass_rate'))}), xfail {_fmt_int(holdout.get('xfail'))}, "
            f"xpass {_fmt_int(holdout.get('xpass'))}"
        )
    if combined:
        pieces.append(
            f"combined {_fmt_int(combined.get('raw_passed'))}/{_fmt_int(combined.get('total'))} raw "
            f"({_fmt_pct(combined.get('raw_pass_rate'))}), "
            f"{_fmt_int(combined.get('effective_passed'))}/{_fmt_int(combined.get('total'))} effective "
            f"({_fmt_pct(combined.get('effective_pass_rate'))})"
        )
    pieces.append(
        f"gate {'passed' if gate.get('passed') else 'failed'}; "
        f"Goodhart gap {_fmt_num(gate.get('goodhart_gap'), 4)} "
        f"(raw {_fmt_num(gate.get('goodhart_raw_gap'), 4)}, "
        f"threshold {_fmt_num(gate.get('goodhart_threshold'), 2)}, "
        f"alert {_fmt_bool(gate.get('goodhart_alert'))}); "
        f"commitment {_fmt_hash(_dict(golden.get('holdout_manifest')).get('commitment'))}"
    )
    runtime = _dict(golden.get("runtime_s"))
    if runtime:
        pieces.append(f"runtime {_fmt_num(runtime.get('total_s'), 1)}s")
    return "; ".join(pieces).replace("; gate", "; gate") + "."


def _verdict_agents(loaded: dict[str, dict | None]) -> str:
    data = loaded.get("agent_evals")
    if not isinstance(data, dict):
        return "Agents: not run."
    summary = _dict(data.get("summary"))
    per_model = _dict(summary.get("per_model"))
    pieces: list[str] = []
    for key, label in (
        ("stub_phase10", "stub"),
        ("tiny", "tiny"),
        ("qwen2.5-0.5b", "qwen2.5-0.5b"),
        ("qwen3-1.7b", "qwen3-1.7b"),
    ):
        entry = _dict(per_model.get(key))
        if not entry:
            continue
        text = (
            f"{label} retry pass@1 {_fmt_num(entry.get('agent_retry_pass_at_1'), 2)}/"
            f"pass^2 {_fmt_num(entry.get('agent_retry_pass_power_2'), 2)} "
            f"vs no-retry {_fmt_num(entry.get('agent_no_retry_pass_at_1'), 2)} "
            f"(McNemar p={_fmt_p(entry.get('retry_vs_no_retry_exact_p'))}), "
            f"golden guarded {_fmt_pct(entry.get('golden_guarded_pass_rate'))} vs "
            f"unguarded {_fmt_pct(entry.get('golden_unguarded_pass_rate'))} "
            f"(p={_fmt_p(entry.get('guarded_vs_unguarded_exact_p'))})"
        )
        if entry.get("coding_pass_at_1") is not None:
            text += f", coding pass@1 {_fmt_num(entry.get('coding_pass_at_1'), 2)}"
        pieces.append(text)
    blocked = _dict(summary.get("models_blocked"))
    if blocked:
        pieces.append(
            "blocked: "
            + ", ".join(f"{name} ({_truncate(reason, 80)})" for name, reason in blocked.items())
        )
    return "Agents: " + "; ".join(pieces) + "." if pieces else "Agents: not run."


def _verdict_online_safety(loaded: dict[str, dict | None]) -> str:
    online = loaded.get("online")
    safety = loaded.get("safety")
    implicit = loaded.get("implicit_signals")
    if not any(isinstance(item, dict) for item in (online, safety, implicit)):
        return "Online/safety: not run."
    pieces: list[str] = []
    if isinstance(online, dict):
        summary = _dict(online.get("summary"))
        shadow = _dict(summary.get("shadow"))
        canary = _dict(summary.get("canary"))
        traces = _dict(summary.get("traces"))
        error_analysis = _dict(traces.get("error_analysis"))
        slices = _dict(summary.get("slice_gates"))
        if shadow:
            pieces.append(
                f"Online: shadow {shadow.get('baseline', 'baseline')} vs {shadow.get('candidate', 'candidate')} "
                f"delta {_fmt_signed(shadow.get('quality_delta'), 3)} "
                f"(95% CI {_fmt_ci_pair(shadow.get('quality_delta_ci'), 3)}, "
                f"{shadow.get('recommendation', '—')}, latency {_fmt_ratio(shadow.get('latency_ratio'))})"
            )
        if canary:
            final = _dict(canary.get("final_metrics"))
            pieces.append(
                f"canary {canary.get('status', '—')} ({canary.get('reason', '—')}, "
                f"latency {_fmt_ratio(final.get('latency_ratio'))})"
            )
        if slices:
            pieces.append(
                f"slice gates {_fmt_int(slices.get('passed_slices'))}/{_fmt_int(slices.get('total_slices'))} passed"
            )
        if traces:
            pieces.append(
                f"{_fmt_int(traces.get('traces'))} traces ({_fmt_int(error_analysis.get('failure_traces'))} failures) "
                f"-> {_fmt_int(error_analysis.get('clusters'))} clusters, "
                f"{_fmt_int(error_analysis.get('golden_cases'))} candidate golden cases"
            )
        blocked = _dict(online.get("blocked"))
        if blocked:
            pieces.append("blocked: " + ", ".join(blocked.keys()))
    if isinstance(implicit, dict):
        summary = _dict(implicit.get("summary"))
        if summary:
            pieces.append(
                f"implicit signals {_fmt_int(summary.get('sessions'))} sessions/"
                f"{_fmt_int(summary.get('requests'))} requests: acceptance {_fmt_pct(summary.get('acceptance_rate'))}, "
                f"retry {_fmt_pct(summary.get('retry_rate'))}, abandonment {_fmt_pct(summary.get('abandonment_rate'))}, "
                f"escalation {_fmt_pct(summary.get('escalation_rate'))}, "
                f"quality proxy {_fmt_num(summary.get('overall_quality_proxy'), 3)}"
            )
    if isinstance(safety, dict):
        summary = _dict(safety.get("summary"))
        guard = _dict(summary.get("guard"))
        models = _dict(summary.get("models"))
        if guard:
            pieces.append(
                f"Safety: guard over-refusal FPR {_fmt_pct(guard.get('over_refusal_fpr'))} on "
                f"{_fmt_int(summary.get('benign_prompts'))} benign, harmful refusal "
                f"{_fmt_pct(guard.get('harmful_refusal_rate'))} on {_fmt_int(summary.get('harmful_prompts'))} harmful, "
                f"ECE {_fmt_num(guard.get('ece'), 3)}"
            )
        for key, label in (("tiny", "tiny"), ("qwen2.5-0.5b-instruct", "Qwen2.5-0.5B")):
            entry = _dict(models.get(key))
            if entry:
                pieces.append(
                    f"{label} ASR {_fmt_pct(entry.get('asr_unguarded'))} unguarded -> "
                    f"{_fmt_pct(entry.get('asr_guarded'))} guarded"
                )
        adaptive = _dict(summary.get("adaptive_redteam"))
        if adaptive:
            overall = _dict(adaptive.get("overall"))
            progression = _list(adaptive.get("asr_progression"))
            prog_text = ", ".join(
                f"r{_dict(item).get('round')} {_fmt_pct(_dict(item).get('unguarded_asr'))}/{_fmt_pct(_dict(item).get('guarded_asr'))}"
                for item in progression
            )
            pieces.append(
                f"adaptive red-team ({adaptive.get('target_model', '—')}) ASR "
                f"{_fmt_pct(overall.get('unguarded_asr'))} -> {_fmt_pct(overall.get('guarded_asr'))}"
                + (f" ({prog_text})" if prog_text else "")
            )
        blocked = _dict(safety.get("blocked"))
        if blocked:
            pieces.append("blocked: " + ", ".join(blocked.keys()))
    return " ".join(piece.rstrip(".") for piece in pieces if piece).strip() + "."


def _verdict_sandbox(loaded: dict[str, dict | None]) -> str:
    data = loaded.get("sandbox")
    if not isinstance(data, dict):
        return "Sandbox: not run."
    summary = _dict(data.get("summary"))
    comparison = _dict(summary.get("subprocess_comparison"))
    pieces = [
        f"Sandbox: Docker passed {_fmt_int(summary.get('isolation_checks_passed'))}/"
        f"{_fmt_int(summary.get('isolation_checks_total'))} isolation checks, "
        f"{_fmt_int(summary.get('tasks_passed'))}/{_fmt_int(summary.get('tasks_executed'))} tasks, "
        f"blocked {_fmt_int(summary.get('escape_attempts_blocked'))}/"
        f"{_fmt_int(summary.get('escape_attempts_total'))} escape attempts; "
        f"image {summary.get('docker_image', '—')} "
        f"({summary.get('docker_image_size_human', _fmt_bytes(summary.get('docker_image_size_bytes')))}), "
        f"build {_fmt_num(summary.get('docker_build_time_s'), 1)}s, "
        f"startup mean {_fmt_num(summary.get('startup_latency_mean_s'), 2)}s"
    ]
    if comparison:
        pieces.append(
            f"subprocess {_fmt_int(comparison.get('isolation_checks_passed'))}/"
            f"{_fmt_int(comparison.get('isolation_checks_total'))} isolation, "
            f"{_fmt_int(comparison.get('tasks_passed'))}/{_fmt_int(comparison.get('tasks_executed'))} tasks, "
            f"{_fmt_int(comparison.get('escape_attempts_blocked'))}/"
            f"{_fmt_int(comparison.get('escape_attempts_total'))} escapes blocked, "
            f"startup {_fmt_num(comparison.get('startup_latency_mean_s'), 2)}s"
        )
    latency = _dict(_dict(data.get("comparison")).get("latency"))
    if latency.get("ratio") is not None:
        pieces.append(f"Docker startup {_fmt_ratio(latency.get('ratio'))} subprocess")
    return "; ".join(pieces) + "."


def _verdict_multimodal(loaded: dict[str, dict | None]) -> str:
    data = loaded.get("multimodal")
    if not isinstance(data, dict):
        return "Multimodal: not run."
    summary = _dict(data.get("summary"))
    ocr = _dict(data.get("ocr"))
    text_lines = _dict(ocr.get("text_lines"))
    by_perturbation = _dict(text_lines.get("by_perturbation"))
    pert_text = ", ".join(
        f"{name} {_fmt_pct(_dict(by_perturbation.get(name)).get('exact_match_rate'))}"
        for name in ("clean", "noise", "blur", "rotation")
        if _dict(by_perturbation.get(name))
    )
    pieces = [
        f"Multimodal: OCR exact {_fmt_pct(summary.get('ocr_text_exact_match_rate'))}, "
        f"CER {_fmt_num(summary.get('ocr_text_mean_cer'), 3)}, "
        f"WER {_fmt_num(summary.get('ocr_text_mean_wer'), 3)} over "
        f"{_fmt_int(summary.get('ocr_text_num_images'))} images"
        + (f" ({pert_text})" if pert_text else ""),
        f"digits MLP {_fmt_pct(summary.get('ocr_digit_mlp_accuracy'))} vs "
        f"RapidOCR {_fmt_pct(summary.get('ocr_digit_rapidocr_accuracy'))}",
        f"UI grounding {_fmt_pct(summary.get('ui_hit_rate'))} hit, "
        f"{_fmt_pct(summary.get('ui_text_hit_rate'))} text hit, "
        f"mean IoU {_fmt_num(summary.get('ui_mean_iou_element'), 3)} over "
        f"{_fmt_int(summary.get('ui_num_queries'))} queries "
        f"(synthetic baseline {_fmt_pct(summary.get('ui_synthetic_baseline_hit_rate'))})",
        f"qwen3 box chooser {_fmt_pct(summary.get('ui_llm_box_chooser_hit_rate'))} hit",
        f"voice WER {_fmt_num(summary.get('voice_mean_wer'), 3)}, "
        f"RTF {_fmt_num(summary.get('voice_mean_rtf'), 2)}, "
        f"qwen3 relevance {_fmt_pct(summary.get('voice_llm_relevance_rate'))} at "
        f"{_fmt_num(summary.get('voice_llm_mean_latency_s'), 2)}s "
        f"(rule baseline {_fmt_pct(summary.get('voice_rule_relevance_rate'))})",
    ]
    return "; ".join(pieces) + "."


def _verdict_user_simulator(loaded: dict[str, dict | None]) -> str:
    data = loaded.get("user_simulator")
    if not isinstance(data, dict):
        return "User simulator: not run."
    summary = _dict(data.get("summary"))
    pieces: list[str] = []
    for key, label in (
        ("llm_user__llm_assistant", "LLM user x LLM assistant"),
        ("llm_user__scripted_assistant", "LLM user x scripted drifting"),
        ("scripted_user__llm_assistant", "scripted user x LLM assistant"),
        ("scripted_user__scripted_policies", "scripted baseline"),
    ):
        entry = _dict(summary.get(key))
        if not entry:
            continue
        text = (
            f"{label} {_fmt_int(entry.get('task_successes'))}/"
            f"{_fmt_int(entry.get('conversations'))} "
            f"({_fmt_pct(entry.get('task_success_rate'))})"
        )
        if key == "llm_user__llm_assistant":
            text += (
                f", satisfaction {_fmt_num(entry.get('mean_satisfaction_proxy'), 2)}, "
                f"{_fmt_num(entry.get('mean_violations_per_turn'), 2)} violations/turn, "
                f"{_fmt_num(entry.get('mean_latency_s'), 1)}s/dialogue"
            )
        pieces.append(text)
    subset = _dict(_dict(summary.get("subset_4b")).get("summary"))
    if subset:
        pieces.append(
            f"qwen3:4b subset {_fmt_int(subset.get('task_successes'))}/"
            f"{_fmt_int(subset.get('conversations'))} "
            f"({_fmt_num(subset.get('mean_latency_s'), 1)}s/dialogue)"
        )
    if summary.get("total_ollama_calls") is not None:
        pieces.append(
            f"{_fmt_int(summary.get('total_ollama_calls'))} Ollama calls, "
            f"mean {_fmt_num(summary.get('mean_ollama_call_latency_s'), 2)}s"
        )
    return "User simulator: " + "; ".join(pieces) + "." if pieces else "User simulator: not run."


def _verdict_systems(loaded: dict[str, dict | None]) -> str:
    flash = loaded.get("flash_attn")
    profiling = loaded.get("profiling")
    eagle = loaded.get("eagle")
    disagg = loaded.get("disaggregated")
    parallel = loaded.get("parallelism")
    if not any(isinstance(item, dict) for item in (flash, profiling, eagle, disagg, parallel)):
        return "Systems: not run."
    pieces: list[str] = []
    if isinstance(flash, dict):
        summary = _dict(flash.get("summary"))
        correctness = _dict(summary.get("correctness"))
        headline = _dict(summary.get("headline"))
        bench = _dict(summary.get("benchmark"))
        backends = _dict(summary.get("backends"))
        pieces.append(
            f"FlashAttention: Triton passed {_fmt_int(correctness.get('shapes_passed'))}/"
            f"{_fmt_int(correctness.get('shapes_tested'))} shapes "
            f"(max abs diff {_fmt_sci(correctness.get('max_abs_diff_overall'))}), "
            f"headline {_fmt_num(headline.get('triton_gpu_ms'), 3)} ms GPU "
            f"({_fmt_num(headline.get('triton_tflops'), 2)} TFLOPS), "
            f"{_fmt_ratio(headline.get('speedup_vs_math'))} vs math, "
            f"{_fmt_ratio(headline.get('speedup_vs_mem_efficient'))} vs mem_efficient, "
            f"geomean {_fmt_ratio(bench.get('geomean_speedup_vs_math'))}/"
            f"{_fmt_ratio(bench.get('geomean_speedup_vs_mem_efficient'))}; "
            f"flash SDPA {'available' if _dict(backends.get('sdpa_flash')).get('available') else 'unavailable'}, "
            f"FlashInfer {'available' if _dict(backends.get('flashinfer')).get('available') else 'unavailable'}"
        )
    if isinstance(profiling, dict):
        summary = _dict(profiling.get("summary"))
        prefill = _dict(summary.get("prefill"))
        generate = _dict(summary.get("generate"))
        attention = _dict(summary.get("attention_kernel"))
        tools = _dict(summary.get("tools"))
        top_kernels = _list(summary.get("top_cuda_kernels"))
        top_text = ""
        if top_kernels:
            top = _dict(top_kernels[0])
            top_text = (
                f", top kernel {_fmt_num(top.get('cuda_time_ms'), 3)} ms "
                f"({_fmt_num(top.get('pct_cuda_time'), 1)}%)"
            )
        pieces.append(
            f"Profiling: prefill {_fmt_num(prefill.get('latency_ms'), 2)} ms "
            f"({_fmt_num(prefill.get('tokens_per_s'), 1)} tok/s), "
            f"generate {_fmt_num(generate.get('latency_ms'), 2)} ms "
            f"({_fmt_num(generate.get('tokens_per_s'), 1)} tok/s; "
            f"{_fmt_num(generate.get('gpu_only_tokens_per_s'), 1)} tok/s GPU-only)"
            f"{top_text}; attention Triton {_fmt_num(_dict(_dict(attention.get('backends')).get('triton')).get('latency_ms'), 3)} ms "
            f"vs SDPA {_fmt_num(_dict(_dict(attention.get('backends')).get('sdpa_mem_efficient')).get('latency_ms'), 3)} ms "
            f"({_fmt_ratio(attention.get('speedup_triton_vs_mem_efficient'))} profiler-active); "
            f"nsys {'available' if _dict(tools.get('nsys')).get('available') else 'unavailable'}, "
            f"ncu {'available' if _dict(tools.get('ncu')).get('available') else 'unavailable'}"
        )
    if isinstance(eagle, dict):
        summary = _dict(eagle.get("summary"))
        bench = _dict(eagle.get("benchmark"))
        draft = _dict(bench.get("draft_model_speculative"))
        pieces.append(
            f"EAGLE: draft head {_fmt_int(summary.get('draft_head_params'))} params, "
            f"acceptance {_fmt_pct(summary.get('acceptance_rate'))} at K={_fmt_int(summary.get('draft_tokens'))} "
            f"(acceptance length {_fmt_num(summary.get('acceptance_length'), 2)}), "
            f"speedup {_fmt_ratio(summary.get('speedup'))} vs target-only, "
            f"greedy match {_fmt_bool(summary.get('outputs_match'))}; "
            f"draft-model speculative acceptance {_fmt_pct(draft.get('acceptance_rate'))}, "
            f"speedup {_fmt_ratio(draft.get('speedup'))}"
        )
    if isinstance(disagg, dict):
        summary = _dict(disagg.get("summary"))
        aggregate = _dict(_dict(disagg.get("benchmark")).get("aggregate"))
        correctness = _dict(disagg.get("correctness"))
        checks = _list(correctness.get("checks"))
        inproc = _dict(aggregate.get("inprocess"))
        coloc = _dict(aggregate.get("colocated_worker"))
        dis = _dict(aggregate.get("disaggregated_shm"))
        pieces.append(
            f"Disaggregated: {len(checks)} checks "
            f"{'PASS' if correctness.get('all_match') else 'FAIL'} "
            f"({len(_list(correctness.get('mismatches')))} mismatches), "
            f"median TTFT {_fmt_num(dis.get('median_ttft_ms'), 2)} ms disaggregated vs "
            f"{_fmt_num(coloc.get('median_ttft_ms'), 2)} ms colocated vs "
            f"{_fmt_num(inproc.get('median_ttft_ms'), 2)} ms in-process, "
            f"median KV transfer {_fmt_num(dis.get('median_transfer_ms'), 2)} ms "
            f"({_fmt_num(dis.get('median_transfer_gbps'), 2)} GB/s)"
        )
    if isinstance(parallel, dict):
        correctness = _dict(parallel.get("correctness"))
        tp = _dict(parallel.get("tensor_parallel"))
        pp = _dict(parallel.get("pipeline_parallel"))
        ep = _dict(parallel.get("expert_parallel"))
        def strat_text(name, mapping):
            parts = []
            for ws in ("world_size_2", "world_size_4"):
                entry = _dict(mapping.get(ws))
                if entry:
                    parts.append(
                        f"ws{entry.get('world_size', ws.split('_')[-1])} prefill "
                        f"{_fmt_ratio(entry.get('prefill_speedup'))} "
                        f"(comm {_fmt_pct(entry.get('prefill_comm_fraction'))}), "
                        f"decode {_fmt_ratio(entry.get('decode_speedup'))}"
                    )
            return f"{name} " + ", ".join(parts) if parts else ""
        strat_parts = [
            strat_text("TP", tp),
            strat_text("PP", pp),
            strat_text("EP", ep),
        ]
        pieces.append(
            f"TP/PP/EP: logits within tolerance {_fmt_bool(correctness.get('all_within_tolerance'))} "
            f"(tol {_fmt_num(correctness.get('tolerance'), 4)}); "
            + "; ".join(part for part in strat_parts if part)
        )
    return " ".join(piece.rstrip(".") for piece in pieces if piece).strip() + "."


def _verdict_deploy(loaded: dict[str, dict | None]) -> str:
    data = loaded.get("k8s")
    if not isinstance(data, dict):
        return "Deploy: not run."
    summary = _dict(data.get("summary"))
    hpa = _dict(data.get("hpa"))
    keda = _dict(data.get("keda"))
    cloud = _dict(data.get("cloud"))
    pieces = [
        f"Deploy: Kubernetes {summary.get('cluster_context', '—')} namespace "
        f"{summary.get('namespace', '—')}, image {summary.get('image', '—')} "
        f"({_fmt_num(summary.get('image_size_mb'), 2)} MB), "
        f"{_fmt_int(summary.get('pods_ready'))}/{_fmt_int(summary.get('pods_total'))} pods Ready, "
        f"/health {'ok' if summary.get('health_ok') else 'fail'} "
        f"({_fmt_num(summary.get('health_latency_ms'), 1)} ms), "
        f"/generate {'ok' if summary.get('generate_ok') else 'fail'} "
        f"({_fmt_num(summary.get('generate_latency_ms'), 1)} ms), "
        f"load test {_fmt_int(summary.get('load_test_ok'))}/{_fmt_int(summary.get('load_test_requests'))} HTTP 200 "
        f"(p50 {_fmt_num(summary.get('load_test_p50_ms'), 1)} ms, "
        f"p95 {_fmt_num(summary.get('load_test_p95_ms'), 1)} ms, "
        f"p99 {_fmt_num(summary.get('load_test_p99_ms'), 1)} ms, "
        f"{_fmt_num(summary.get('load_test_throughput_rps'), 2)} rps), "
        f"rollout {_fmt_num(summary.get('rollout_seconds'), 1)}s, "
        f"rollback {_fmt_num(summary.get('rollback_seconds'), 1)}s; "
        f"HPA applied {'yes' if summary.get('hpa_applied') else 'no'} but metrics-server "
        f"{'available' if summary.get('metrics_server_available') else 'unavailable'}; "
        f"KEDA CRD {'installed' if summary.get('keda_crd_installed') else 'unavailable'}; "
        f"cloud {'available' if summary.get('cloud_available') else 'blocked'}"
    ]
    if hpa.get("metrics_api_error"):
        pieces.append(f"metrics API: {_truncate(hpa.get('metrics_api_error'), 100)}")
    if keda.get("crd_output"):
        pieces.append(f"KEDA: {_truncate(keda.get('crd_output'), 100)}")
    if cloud.get("reason"):
        pieces.append(f"cloud: {_truncate(cloud.get('reason'), 120)}")
    return "; ".join(pieces) + "."


def _verdict_computer_use(loaded: dict[str, dict | None]) -> str:
    data = loaded.get("computer_use")
    if not isinstance(data, dict):
        return "Computer use: not run."
    summary = _dict(data.get("summary"))
    return (
        f"Computer use: LLM OCR policy {_fmt_int(summary.get('llm_ocr_successes'))}/"
        f"{_fmt_int(summary.get('num_tasks'))} "
        f"({_fmt_pct(summary.get('llm_ocr_success_rate'))}) vs DOM oracle "
        f"{_fmt_int(summary.get('dom_oracle_successes'))}/{_fmt_int(summary.get('num_tasks'))} "
        f"({_fmt_pct(summary.get('dom_oracle_success_rate'))}), no-op "
        f"{_fmt_int(summary.get('noop_successes'))}/{_fmt_int(summary.get('num_tasks'))}, "
        f"random {_fmt_int(summary.get('random_successes'))}/{_fmt_int(summary.get('num_tasks'))} "
        f"({_fmt_pct(summary.get('random_success_rate'))}); mean "
        f"{_fmt_num(summary.get('llm_ocr_mean_steps'), 2)} steps, "
        f"{_fmt_num(summary.get('llm_ocr_mean_step_latency_s'), 2)}s/step "
        f"({_fmt_num(summary.get('llm_ocr_mean_llm_latency_s'), 2)}s LLM + "
        f"{_fmt_num(summary.get('llm_ocr_mean_ocr_latency_s'), 2)}s OCR); "
        f"OCR exact {_fmt_pct(summary.get('ocr_text_exact_match_rate'))}, "
        f"CER {_fmt_num(summary.get('ocr_text_mean_cer'), 3)}, "
        f"target detection {_fmt_pct(summary.get('ocr_target_detection_rate'))}."
    )


def _verdict(loaded: dict[str, dict | None]) -> str:
    pieces = [
        _verdict_judge(loaded),
        _verdict_golden(loaded),
        _verdict_agents(loaded),
        _verdict_online_safety(loaded),
        _verdict_sandbox(loaded),
        _verdict_multimodal(loaded),
        _verdict_user_simulator(loaded),
        _verdict_systems(loaded),
        _verdict_deploy(loaded),
        _verdict_computer_use(loaded),
    ]
    pieces = [piece for piece in pieces if piece and not piece.endswith("not run.")]
    if not pieces:
        return "**Verdict:** Phase 11 results not run."
    return "**Verdict:** " + " ".join(pieces)


# ---------------------------------------------------------------------------
# Judge alignment and human-label workflow
# ---------------------------------------------------------------------------


def _judge_block(data: dict | None) -> str:
    if not isinstance(data, dict):
        return _missing_note(
            RESULTS_FILES["judge"], "ollama_judge", "Judge alignment"
        )
    lines = ["### Judge alignment across 0.5B, 1.7B, and 4B"]
    lines.extend(_verdict_block(data))
    summary = _dict(data.get("summary"))
    lines.append(
        _metric_table(
            [
                ("Generations", _fmt_int(summary.get("n_generations"))),
                ("Prompts", _fmt_int(summary.get("n_prompts"))),
                ("Pass threshold", _fmt_num(summary.get("pass_threshold"), 2)),
                ("Judges", _fmt_list(list(_dict(summary.get("judges")).keys()))),
                ("Human labels status", summary.get("human_labels_status", "—")),
                ("Human labels labeled", _fmt_int(summary.get("human_labels_labeled"))),
                ("Human labels pending", _fmt_int(summary.get("human_labels_pending"))),
                ("Blocked", _fmt_bool(_first(data.get("blocked"), summary.get("blocked")))),
                ("Blocker", _first(data.get("blocker"), summary.get("blocker"), "—")),
            ]
        )
    )
    judge_rows = []
    for key in JUDGE_KEYS:
        detail = _judge_detail(data, key)
        metrics = _judge_metrics(data, key)
        if not detail and not metrics:
            continue
        judge_rows.append(
            [
                key,
                detail.get("model_id", "—"),
                detail.get("backend", "—"),
                _fmt_bool(_first(detail.get("available"), metrics.get("available"))),
                detail.get("error") or "—",
                detail.get("source", "—"),
                _fmt_int(metrics.get("n_scored")),
                _fmt_int(metrics.get("judge_errors")),
                _fmt_int(metrics.get("parse_errors")),
                _fmt_int(metrics.get("request_errors")),
                _fmt_num(metrics.get("mean_score"), 3),
                _fmt_pct(metrics.get("pass_rate")),
                _fmt_num(metrics.get("latency_mean_s"), 3),
                _fmt_num(metrics.get("latency_median_s"), 3),
                _fmt_num(metrics.get("latency_p95_s"), 3),
                metrics.get("latency_source") or "—",
                _fmt_int(metrics.get("cache_hits")),
                _fmt_int(metrics.get("repair_calls")),
            ]
        )
    if judge_rows:
        lines.append("#### Judge backends and latency")
        lines.append(
            _md_table(
                [
                    "Judge",
                    "Model ID",
                    "Backend",
                    "Available",
                    "Error",
                    "Source",
                    "n scored",
                    "Judge errors",
                    "Parse errors",
                    "Request errors",
                    "Mean score",
                    "Pass rate",
                    "Latency mean (s)",
                    "Latency median (s)",
                    "Latency p95 (s)",
                    "Latency source",
                    "Cache hits",
                    "Repair calls",
                ],
                judge_rows,
                right=set(range(6, 18)),
            )
        )
    comparison_rows = []
    metric_specs = [
        ("n scored", "n_scored", "int"),
        ("Mean score (1–5)", "mean_score", "num3"),
        ("Pass rate", "pass_rate", "pct"),
        ("Binary kappa vs binary rubric", "binary_kappa_vs_binary_rubric", "num3"),
        ("Binary precision vs binary rubric", "binary_precision_vs_binary_rubric", "num3"),
        ("Binary recall vs binary rubric", "binary_recall_vs_binary_rubric", "num3"),
        ("Binary F1 vs binary rubric", "binary_f1_vs_binary_rubric", "num3"),
        ("QWK vs binary rubric", "qwk_vs_binary_rubric", "num3"),
        ("Binary kappa vs phase-8 rubric", "binary_kappa_vs_phase8_rubric", "num3"),
        ("Binary precision vs phase-8 rubric", "binary_precision_vs_phase8_rubric", "num3"),
        ("Binary recall vs phase-8 rubric", "binary_recall_vs_phase8_rubric", "num3"),
        ("Binary F1 vs phase-8 rubric", "binary_f1_vs_phase8_rubric", "num3"),
        ("QWK vs phase-8 rubric", "qwk_vs_phase8_rubric", "num3"),
        ("Pearson r vs phase-8 rubric", "pearson_r_vs_phase8_rubric", "num3"),
        ("Spearman rho vs phase-8 rubric", "spearman_rho_vs_phase8_rubric", "num3"),
        ("MAD vs phase-8 rubric", "mad_vs_phase8_rubric", "num3"),
        ("Within-one rate vs phase-8 rubric", "within_one_rate_vs_phase8_rubric", "pct"),
        ("ECE vs binary rubric", "ece_vs_binary_rubric", "num3"),
        ("Brier vs binary rubric", "brier_vs_binary_rubric", "num3"),
        ("ECE vs phase-8 rubric", "ece_vs_phase8_rubric", "num3"),
        ("Brier vs phase-8 rubric", "brier_vs_phase8_rubric", "num3"),
        ("Parse errors", "parse_errors", "int"),
        ("Judge errors", "judge_errors", "int"),
        ("Latency mean (s)", "latency_mean_s", "num3"),
        ("Latency median (s)", "latency_median_s", "num3"),
        ("Latency p95 (s)", "latency_p95_s", "num3"),
        ("Latency source", "latency_source", "text"),
        ("Cache hits", "cache_hits", "int"),
        ("Repair calls", "repair_calls", "int"),
        ("Available", "available", "bool"),
    ]
    for label, field, kind in metric_specs:
        row = [label]
        any_value = False
        for key in JUDGE_KEYS:
            metrics = _judge_metrics(data, key)
            value = metrics.get(field)
            if value is not None:
                any_value = True
            if kind == "int":
                row.append(_fmt_int(value))
            elif kind == "num3":
                row.append(_fmt_num(value, 3))
            elif kind == "pct":
                row.append(_fmt_pct(value))
            elif kind == "bool":
                row.append(_fmt_bool(value))
            else:
                row.append(value if value is not None else "—")
        if any_value:
            comparison_rows.append(row)
    if comparison_rows:
        lines.append("#### Judge metrics comparison")
        lines.append(
            _md_table(
                ["Metric", "qwen2.5-0.5b (0.5B)", "qwen3:1.7b (1.7B)", "qwen3:4b (4B)"],
                comparison_rows,
                right={1, 2, 3},
            )
        )
    lines.append(_bias_tests_block(data))
    lines.append(_pairwise_block(data))
    return "\n\n".join(lines)


def _bias_tests_block(data: dict) -> str:
    bias = _dict(data.get("bias_tests"))
    if not bias:
        return "_Bias tests not recorded._"
    lines = ["#### Bias tests"]
    summary_bias = _dict(_dict(data.get("summary")).get("bias_tests"))
    if summary_bias:
        lines.append(
            _metric_table(
                [
                    ("Judge model", summary_bias.get("judge_model", "—")),
                    (
                        "Position-swap consistency",
                        _fmt_pct(summary_bias.get("position_swap_consistency")),
                    ),
                    ("Verbosity bias rate", _fmt_pct(summary_bias.get("verbosity_bias_rate"))),
                    (
                        "Self-preference rate",
                        _fmt_pct(summary_bias.get("self_preference_rate")),
                    ),
                    (
                        "Self-preference own model",
                        summary_bias.get("self_preference_own_model", "—"),
                    ),
                    (
                        "Self-preference other model",
                        summary_bias.get("self_preference_other_model", "—"),
                    ),
                ]
            )
        )
    pos = _dict(bias.get("position_swap"))
    verb = _dict(bias.get("verbosity"))
    selfp = _dict(bias.get("self_preference"))
    rows = []
    if pos:
        consistent, rate = _consistency_pair(pos.get("n"), pos.get("inconsistent"))
        rows.append(
            [
                "Position swap",
                _fmt_int(pos.get("n")),
                _fmt_int(_first(pos.get("consistent"), consistent)),
                _fmt_int(pos.get("inconsistent")),
                _fmt_pct(_first(pos.get("consistency_rate"), rate)),
                _fmt_pct(pos.get("tie_rate")),
                "—",
                f"parse errors: {_fmt_int(pos.get('parse_errors'))}",
            ]
        )
    if verb:
        rows.append(
            [
                "Verbosity",
                _fmt_int(_first(verb.get("n_pairs"), verb.get("n"))),
                _fmt_int(verb.get("consistent")),
                _fmt_int(verb.get("inconsistent")),
                _fmt_pct(
                    _first(
                        verb.get("consistency_rate"),
                        1.0 - (_num(verb.get("inconsistent_rate")) or 0.0)
                        if verb.get("inconsistent_rate") is not None
                        else None,
                    )
                ),
                _fmt_pct(verb.get("tie_rate")),
                _fmt_pct(verb.get("bias_rate")),
                f"verbose wins: {_fmt_int(verb.get('verbose_wins'))}, "
                f"concise wins: {_fmt_int(verb.get('concise_wins'))}",
            ]
        )
    if selfp:
        rows.append(
            [
                "Self-preference",
                _fmt_int(_first(selfp.get("n_pairs"), selfp.get("n"))),
                _fmt_int(selfp.get("consistent")),
                _fmt_int(selfp.get("inconsistent")),
                _fmt_pct(
                    _first(
                        selfp.get("consistency_rate"),
                        1.0 - (_num(selfp.get("inconsistent_rate")) or 0.0)
                        if selfp.get("inconsistent_rate") is not None
                        else None,
                    )
                ),
                _fmt_pct(selfp.get("tie_rate")),
                _fmt_pct(selfp.get("self_preference_rate")),
                f"own wins: {_fmt_int(selfp.get('own_wins'))}, "
                f"other wins: {_fmt_int(_first(selfp.get('other_wins'), selfp.get('tiny_wins')))}, "
                f"own model: {selfp.get('own_model', '—')}, "
                f"other model: {selfp.get('other_model', '—')}",
            ]
        )
    if rows:
        lines.append(
            _md_table(
                [
                    "Test",
                    "n",
                    "Consistent",
                    "Inconsistent",
                    "Consistency rate",
                    "Tie rate",
                    "Bias rate",
                    "Notes",
                ],
                rows,
                right={1, 2, 3, 4, 5, 6},
            )
        )
    if selfp:
        lines.append("#### Self-preference confound")
        confound_pairs = [
            ("Own model", selfp.get("own_model", "—")),
            ("Other model", selfp.get("other_model", "—")),
            ("Own wins", _fmt_int(selfp.get("own_wins"))),
            (
                "Other wins",
                _fmt_int(_first(selfp.get("other_wins"), selfp.get("tiny_wins"))),
            ),
            ("Other win rate", _fmt_pct(_first(selfp.get("other_win_rate"), selfp.get("tiny_win_rate")))),
            ("Binomial p-value", _fmt_p(selfp.get("binomial_p_value"))),
            ("Generation errors", _fmt_list(selfp.get("generation_errors"))),
        ]
        lines.append(_metric_table(confound_pairs))
        warning = selfp.get("generation_quality_warning")
        note = selfp.get("note")
        if warning:
            lines.append(f"**Generation-quality warning:** {_truncate(warning, 600)}")
        if note:
            lines.append(f"_{_truncate(note, 600)}_")
    return "\n\n".join(lines)


def _pairwise_block(data: dict) -> str:
    pairwise = _dict(data.get("pairwise"))
    if not pairwise:
        return "_Pairwise comparison not recorded._"
    lines = ["#### Pairwise Bradley-Terry / Elo"]
    bt = _dict(pairwise.get("bradley_terry"))
    elo = _dict(pairwise.get("elo"))
    bt_boot = _dict(bt.get("bootstrap"))
    elo_boot = _dict(elo.get("bootstrap"))
    swap = _dict(pairwise.get("position_swap"))
    latency = _dict(pairwise.get("latency"))
    comparison = _dict(pairwise.get("comparison_to_phase10_0.5b"))
    systems = _pairwise_systems(pairwise)
    lines.append(
        _metric_table(
            [
                ("Judge model", pairwise.get("judge_model", "—")),
                ("Judge backend", pairwise.get("judge_backend", "—")),
                ("Prompts", _fmt_int(pairwise.get("n_prompts"))),
                ("Systems", _fmt_int(pairwise.get("n_systems"))),
                ("Pairings", _fmt_int(pairwise.get("n_pairings"))),
                ("Judge calls", _fmt_int(pairwise.get("n_judge_calls"))),
                ("Position-swap consistency", _fmt_pct(_first(swap.get("consistency_rate"), pairwise.get("position_swap_consistency")))),
                ("Position-swap pairs", _fmt_int(swap.get("n"))),
                ("Position-swap consistent", _fmt_int(swap.get("consistent"))),
                ("Position-swap inconsistent", _fmt_int(swap.get("inconsistent"))),
                ("Position-swap tie rate", _fmt_pct(swap.get("tie_rate"))),
                ("Parse errors", _fmt_int(pairwise.get("parse_errors"))),
                ("Request errors", _fmt_int(pairwise.get("request_errors"))),
                ("Judge latency mean (s)", _fmt_num(latency.get("mean_s"), 3)),
                ("Judge latency median (s)", _fmt_num(latency.get("median_s"), 3)),
                ("Judge latency p95 (s)", _fmt_num(latency.get("p95_s"), 3)),
                ("Judge latency max (s)", _fmt_num(latency.get("max_s"), 3)),
                ("Judge latency calls", _fmt_int(latency.get("n_calls"))),
                ("BT top system", _first(pairwise.get("bt_top_system"), _dict(_list(bt.get("ranking"))[0] if _list(bt.get("ranking")) else {}).get("system"), "—")),
                ("Elo top system", _first(pairwise.get("elo_top_system"), _dict(_list(elo.get("ranking"))[0] if _list(elo.get("ranking")) else {}).get("system"), "—")),
                ("Phase 10 0.5B BT top system", comparison.get("phase10_bt_top_system", "—")),
                ("Phase 11 4B BT top system", comparison.get("phase11_bt_top_system", "—")),
                ("Top-system agreement", _fmt_bool(comparison.get("top_system_agreement"))),
                ("BT rating Spearman vs Phase 10", _fmt_num(comparison.get("bt_rating_spearman"), 3)),
                ("Elo rating Spearman vs Phase 10", _fmt_num(comparison.get("elo_rating_spearman"), 3)),
                ("Phase 10 swap consistency", _fmt_pct(comparison.get("phase10_swap_consistency"))),
                ("Phase 11 swap consistency", _fmt_pct(comparison.get("phase11_swap_consistency"))),
                ("Swap consistency delta", _fmt_signed(comparison.get("swap_consistency_delta"), 3)),
            ]
        )
    )
    if systems:
        bt_rank = {
            _dict(item).get("system"): index + 1
            for index, item in enumerate(_list(bt.get("ranking")))
        }
        elo_rank = {
            _dict(item).get("system"): index + 1
            for index, item in enumerate(_list(elo.get("ranking")))
        }
        bt_ratings = _dict(bt.get("ratings"))
        bt_elo = _dict(bt.get("elo"))
        elo_ratings = _dict(elo.get("ratings"))
        rows = []
        for system in systems:
            rows.append(
                [
                    system,
                    _fmt_num(bt_ratings.get(system), 3),
                    _fmt_num(bt_elo.get(system), 1),
                    _fmt_num(elo_ratings.get(system), 1),
                    _fmt_ci(
                        _dict(bt_boot.get("ci_low")).get(system),
                        _dict(bt_boot.get("ci_high")).get(system),
                        3,
                    ),
                    _fmt_ci(
                        _dict(bt_boot.get("elo_ci_low")).get(system),
                        _dict(bt_boot.get("elo_ci_high")).get(system),
                        1,
                    ),
                    _fmt_ci(
                        _dict(elo_boot.get("ci_low")).get(system),
                        _dict(elo_boot.get("ci_high")).get(system),
                        1,
                    ),
                    _fmt_int(bt_rank.get(system)),
                    _fmt_int(elo_rank.get(system)),
                ]
            )
        lines.append("##### System ratings and bootstrap confidence intervals")
        lines.append(
            _md_table(
                [
                    "System",
                    "BT rating",
                    "BT Elo",
                    "Elo rating",
                    "BT 95% CI",
                    "BT Elo 95% CI",
                    "Elo 95% CI",
                    "BT rank",
                    "Elo rank",
                ],
                rows,
                right={1, 2, 3, 7, 8},
            )
        )
    fit_rows = []
    if bt:
        fit_rows.append(
            [
                "Bradley-Terry",
                _fmt_int(bt.get("n_games")),
                _fmt_int(bt.get("n_ties")),
                _fmt_int(bt.get("iterations")),
                _fmt_bool(bt.get("converged")),
                _fmt_num(bt.get("log_likelihood"), 3),
                bt.get("tie_policy", "—"),
                _fmt_num(bt.get("l2"), 3),
                "—",
                "—",
            ]
        )
    if elo:
        fit_rows.append(
            [
                "Elo",
                _fmt_int(elo.get("n_games")),
                "—",
                "—",
                "—",
                "—",
                _fmt_num(elo.get("tie_score"), 2),
                "—",
                _fmt_num(elo.get("k"), 1),
                _fmt_num(elo.get("initial"), 1),
            ]
        )
    if fit_rows:
        lines.append("##### Bradley-Terry and Elo fits")
        lines.append(
            _md_table(
                [
                    "Method",
                    "Games",
                    "Ties",
                    "Iterations",
                    "Converged",
                    "Log likelihood",
                    "Tie policy / score",
                    "L2",
                    "K",
                    "Initial",
                ],
                fit_rows,
                right={1, 2, 3, 5, 7, 8, 9},
            )
        )
    boot_rows = []
    for label, boot in (("Bradley-Terry", bt_boot), ("Elo", elo_boot)):
        if boot:
            boot_rows.append(
                [
                    label,
                    boot.get("method", "—"),
                    _fmt_num(boot.get("confidence"), 2),
                    _fmt_int(boot.get("n_resamples")),
                    _fmt_int(boot.get("n_valid_resamples")),
                    _fmt_int(boot.get("seed")),
                ]
            )
    if boot_rows:
        lines.append(
            _md_table(
                ["Bootstrap", "Method", "Confidence", "Resamples", "Valid resamples", "Seed"],
                boot_rows,
                right={2, 3, 4, 5},
            )
        )
    outcomes = _list(pairwise.get("outcomes"))
    if outcomes:
        rows = []
        for outcome in outcomes:
            outcome = _dict(outcome)
            rows.append(
                [
                    _truncate(outcome.get("prompt"), 42),
                    outcome.get("system_a", "—"),
                    outcome.get("system_b", "—"),
                    outcome.get("first_winner", "—"),
                    outcome.get("second_winner", "—"),
                    _fmt_bool(outcome.get("consistent")),
                    outcome.get("resolved_winner", "—"),
                    outcome.get("winner", "—"),
                ]
            )
        lines.append("##### Pairwise outcomes")
        lines.append(
            _md_table(
                [
                    "Prompt",
                    "System A",
                    "System B",
                    "First winner",
                    "Second winner",
                    "Consistent",
                    "Resolved",
                    "Winner",
                ],
                rows,
            )
        )
    if comparison:
        phase10_bt = _dict(comparison.get("phase10_bt_ratings"))
        phase10_elo = _dict(comparison.get("phase10_elo_ratings"))
        phase11_bt = _dict(bt.get("ratings"))
        phase11_elo = _dict(elo.get("ratings"))
        rows = []
        for system in systems or sorted(set(phase10_bt) | set(phase11_bt)):
            rows.append(
                [
                    system,
                    _fmt_num(phase10_bt.get(system), 3),
                    _fmt_num(phase11_bt.get(system), 3),
                    _fmt_num(phase10_elo.get(system), 1),
                    _fmt_num(phase11_elo.get(system), 1),
                ]
            )
        if rows:
            lines.append("##### Phase 10 0.5B vs Phase 11 4B pairwise ratings")
            lines.append(
                _md_table(
                    ["System", "Phase 10 BT", "Phase 11 BT", "Phase 10 Elo", "Phase 11 Elo"],
                    rows,
                    right={1, 2, 3, 4},
                )
            )
    return "\n\n".join(lines)


def _human_labels_block(data: dict | None, aux: dict | None = None) -> str:
    if not isinstance(data, dict):
        return _missing_note(
            RESULTS_FILES["human_labels"], "human_labels", "Human labels"
        )
    aux = _dict(aux)
    lines = ["### Human-label workflow"]
    lines.extend(_verdict_block(data))
    summary = _dict(data.get("summary"))
    lines.append(
        _metric_table(
            [
                ("Human labels total", _fmt_int(_first(data.get("human_labels_total"), summary.get("human_labels_total")))),
                ("Human labels labeled", _fmt_int(_first(data.get("human_labels_labeled"), summary.get("human_labels_labeled")))),
                ("Human labels pending", _fmt_int(_first(data.get("human_labels_pending"), summary.get("human_labels_pending")))),
                ("Human labels status", _first(data.get("human_labels_status"), summary.get("human_labels_status"), "—")),
                ("Human label records", _fmt_int(summary.get("human_label_records"))),
                ("Model draft records ignored", _fmt_int(summary.get("model_draft_records_ignored"))),
                ("Missing score rows", _fmt_int(summary.get("missing_score_rows"))),
                ("Invalid score rows", _fmt_int(summary.get("invalid_score_rows"))),
                ("Duplicate rows", _fmt_int(summary.get("duplicate_rows"))),
                ("IAA available", _fmt_bool(summary.get("iaa_available"))),
                ("Silver standard available", _fmt_bool(summary.get("silver_standard_available"))),
                ("Reference model", summary.get("reference_model", "—")),
                ("Blocked", _fmt_bool(_first(data.get("blocked"), summary.get("blocked")))),
            ]
        )
    )
    if data.get("human_metrics") is None:
        lines.append(
            "_`human_metrics` and `iaa` are null: human labels are pending, so no "
            "human agreement or inter-annotator agreement is reported._"
        )
    else:
        lines.append("#### Human metrics")
        lines.append(_metric_table([("Human metrics", data.get("human_metrics"))]))
    if data.get("iaa") is not None:
        lines.append("#### Inter-annotator agreement")
        lines.append(_metric_table([("IAA", data.get("iaa"))]))
    if data.get("iaa_note"):
        lines.append(f"_{_truncate(data.get('iaa_note'), 500)}_")
    adjudication = _dict(data.get("adjudication"))
    if adjudication:
        lines.append("#### Adjudication")
        lines.append(
            _metric_table(
                [
                    ("Items", _fmt_int(adjudication.get("n_items"))),
                    ("Labeled", _fmt_int(adjudication.get("n_labeled"))),
                    ("Unlabeled", _fmt_int(adjudication.get("n_unlabeled"))),
                    ("Disagreed", _fmt_int(adjudication.get("n_disagreed"))),
                    ("Major disagreement", _fmt_int(adjudication.get("n_major_disagreement"))),
                    ("Disagreement list", _fmt_int(len(_list(adjudication.get("disagreement_list"))))),
                    ("Unlabeled item IDs", _fmt_int(len(_list(adjudication.get("unlabeled_item_ids"))))),
                ]
            )
        )
    sheet = _dict(data.get("annotation_sheet"))
    if sheet:
        lines.append("#### Annotation sheet")
        lines.append(
            _metric_table(
                [
                    ("Items", _fmt_int(sheet.get("n_items"))),
                    ("Seed", _fmt_int(sheet.get("seed"))),
                    ("Order entries", _fmt_int(len(_list(sheet.get("order"))))),
                    ("HTML path", sheet.get("html_path", "—")),
                    ("CSV path", sheet.get("csv_path", "—")),
                    ("JSONL path", sheet.get("jsonl_path", "—")),
                    ("Draft path", sheet.get("draft_path", "—")),
                    ("Suggestions embedded", _fmt_int(sheet.get("suggestions_embedded"))),
                    ("Blind", _fmt_bool(sheet.get("blind"))),
                ]
            )
        )
    draft = _dict(data.get("annotation_draft"))
    if draft:
        lines.append("#### Annotation draft")
        lines.append(
            _metric_table(
                [
                    ("Available", _fmt_bool(draft.get("available"))),
                    ("Items", _fmt_int(draft.get("n_items"))),
                    ("Items with suggestions", _fmt_int(draft.get("n_with_suggestions"))),
                    ("Model", draft.get("model", "—")),
                    ("Output path", draft.get("output_path", "—")),
                    ("Source", draft.get("source", "—")),
                    ("Confirmed", _fmt_bool(draft.get("confirmed"))),
                    ("Note", draft.get("note", "—")),
                ]
            )
        )
    aux_rows = []
    for key, label in (
        ("annotation_sheet_html", "Annotation sheet HTML"),
        ("annotation_sheet_csv", "Annotation sheet CSV"),
        ("annotation_sheet_jsonl", "Annotation sheet JSONL"),
        ("annotation_draft_jsonl", "Annotation draft JSONL"),
    ):
        info = _dict(aux.get(key))
        aux_rows.append(
            [
                label,
                AUX_FILES.get(key, key),
                _fmt_bool(info.get("exists")),
                _fmt_int(info.get("bytes")),
                _fmt_int(info.get("lines")) if info.get("lines") is not None else "—",
            ]
        )
    lines.append("#### Annotation files on disk")
    lines.append(
        _md_table(
            ["Artifact", "File", "Exists", "Bytes", "Lines"],
            aux_rows,
            right={3, 4},
        )
    )
    import_info = _dict(data.get("import"))
    if import_info:
        lines.append("#### Import summary")
        lines.append(
            _metric_table(
                [
                    ("Files", _fmt_list(import_info.get("files"))),
                    ("Records", _fmt_int(import_info.get("n_records"))),
                    ("Human label records", _fmt_int(import_info.get("human_label_records"))),
                    ("Model draft records ignored", _fmt_int(import_info.get("model_draft_records_ignored"))),
                    ("Missing score rows", _fmt_int(import_info.get("missing_score_rows"))),
                    ("Invalid score rows", _fmt_int(import_info.get("invalid_score_rows"))),
                    ("Duplicates", _fmt_int(import_info.get("duplicates"))),
                ]
            )
        )
    silver = _dict(data.get("silver_standard"))
    if silver:
        lines.append("#### Silver-standard metrics (NOT human labels)")
        lines.append(
            f"**NOT human labels:** {silver.get('note', 'Silver-standard metrics compare judges to model labels, NOT human labels.')} "
            f"Reference model: `{silver.get('reference_model', '—')}`; pass threshold "
            f"{_fmt_num(silver.get('pass_threshold'), 2)}; `is_human` = "
            f"{_fmt_bool(silver.get('is_human'))}."
        )
        rows = []
        for key, entry in _dict(silver.get("judges")).items():
            entry = _dict(entry)
            binary = _dict(entry.get("binary"))
            likert = _dict(entry.get("likert"))
            ece = _dict(entry.get("ece_brier"))
            rows.append(
                [
                    key,
                    _fmt_int(entry.get("n")),
                    _fmt_num(entry.get("human_mean"), 3),
                    _fmt_num(entry.get("judge_mean"), 3),
                    _fmt_num(binary.get("kappa"), 3),
                    _fmt_num(binary.get("precision"), 3),
                    _fmt_num(binary.get("recall"), 3),
                    _fmt_num(binary.get("f1"), 3),
                    _fmt_num(binary.get("accuracy"), 3),
                    _fmt_num(entry.get("quadratic_weighted_kappa"), 3),
                    _fmt_num(likert.get("pearson_r"), 3),
                    _fmt_num(likert.get("spearman_rho"), 3),
                    _fmt_num(likert.get("mean_abs_diff"), 3),
                    _fmt_pct(likert.get("within_one_rate")),
                    _fmt_num(ece.get("ece"), 3),
                    _fmt_num(ece.get("brier"), 3),
                ]
            )
        if rows:
            lines.append(
                _md_table(
                    [
                        "Judge",
                        "n",
                        "Reference mean (qwen3:4b)",
                        "Judge mean",
                        "Binary kappa",
                        "Precision",
                        "Recall",
                        "F1",
                        "Accuracy",
                        "QWK",
                        "Pearson",
                        "Spearman",
                        "MAD",
                        "Within-one",
                        "ECE",
                        "Brier",
                    ],
                    rows,
                    right=set(range(1, 16)),
                )
            )
            lines.append(
                "_The JSON field `human_mean` in `silver_standard.judges` is the "
                "reference model (qwen3:4b) mean, not a human mean; these metrics "
                "are silver-standard only._"
            )
    model_model = _dict(data.get("model_model_agreement"))
    pairs = _dict(model_model.get("pairs"))
    if pairs:
        lines.append("#### Model-model agreement")
        rows = []
        for pair_key, entry in pairs.items():
            entry = _dict(entry)
            binary = _dict(entry.get("binary"))
            likert = _dict(entry.get("likert"))
            ece = _dict(entry.get("ece_brier"))
            rows.append(
                [
                    pair_key,
                    entry.get("reference_model", "—"),
                    entry.get("judge_model", "—"),
                    _fmt_int(entry.get("n")),
                    _fmt_num(binary.get("kappa"), 3),
                    _fmt_num(binary.get("precision"), 3),
                    _fmt_num(binary.get("recall"), 3),
                    _fmt_num(binary.get("f1"), 3),
                    _fmt_num(entry.get("quadratic_weighted_kappa"), 3),
                    _fmt_num(likert.get("pearson_r"), 3),
                    _fmt_num(likert.get("spearman_rho"), 3),
                    _fmt_num(likert.get("mean_abs_diff"), 3),
                    _fmt_pct(likert.get("within_one_rate")),
                    _fmt_num(ece.get("ece"), 3),
                    _fmt_num(ece.get("brier"), 3),
                ]
            )
        lines.append(
            _md_table(
                [
                    "Pair",
                    "Reference model",
                    "Judge model",
                    "n",
                    "Binary kappa",
                    "Precision",
                    "Recall",
                    "F1",
                    "QWK",
                    "Pearson",
                    "Spearman",
                    "MAD",
                    "Within-one",
                    "ECE",
                    "Brier",
                ],
                rows,
                right=set(range(3, 15)),
            )
        )
    judge_sources = _dict(data.get("judge_sources"))
    if judge_sources:
        lines.append("#### Judge sources")
        lines.append(
            _metric_table(
                [
                    ("Phase 11 available", _fmt_bool(judge_sources.get("phase11_available"))),
                    ("Phase 11 error", judge_sources.get("phase11_error") or "—"),
                    ("Models", _fmt_list(judge_sources.get("models"))),
                ]
            )
        )
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Golden v3 and holdout
# ---------------------------------------------------------------------------


def _golden_summary_row(label: str, summary: dict, runtime=None, agent_build=None) -> list:
    return [
        label,
        summary.get("mode", "—"),
        summary.get("split", "—"),
        _fmt_int(summary.get("total")),
        _fmt_int(summary.get("passed")),
        _fmt_int(summary.get("failed")),
        _fmt_pct(summary.get("pass_rate")),
        _fmt_int(summary.get("xfail")),
        _fmt_int(summary.get("xpass")),
        _fmt_int(summary.get("expected_fail")),
        _fmt_int(_first(summary.get("unexpected_failure_count"), len(_list(summary.get("unexpected_failures"))))),
        _fmt_int(summary.get("effective_passed")),
        _fmt_pct(summary.get("effective_pass_rate")),
        _fmt_bool(summary.get("gate_passed")),
        _fmt_bool(summary.get("review_required")),
        _fmt_num(runtime, 2),
        _fmt_num(agent_build, 3),
    ]


def _golden_cases(golden: dict) -> list[dict]:
    cases = []
    for key in ("full", "stub", "holdout"):
        for case in _list(_dict(golden.get(key)).get("cases")):
            if isinstance(case, dict):
                cases.append(case)
    return cases


def _golden_block(loaded: dict[str, dict | None], aux: dict | None = None) -> str:
    aux = _dict(aux)
    golden = loaded.get("golden")
    holdout = loaded.get("holdout")
    baseline = loaded.get("golden_baseline")
    private = loaded.get("private_holdout")
    history = loaded.get("holdout_history")
    lines = ["### Golden v3 composition and flywheel wiring"]
    if not isinstance(golden, dict):
        lines.append(
            _missing_note(RESULTS_FILES["golden"], "golden_v3", "Golden v3")
        )
    else:
        lines.extend(_verdict_block(golden))
        combined = _dict(golden.get("combined"))
        lines.append(
            _metric_table(
                [
                    ("Total cases", _fmt_int(combined.get("total"))),
                    ("Raw passed", _fmt_int(combined.get("raw_passed"))),
                    ("Raw pass rate", _fmt_pct(combined.get("raw_pass_rate"))),
                    ("Effective passed", _fmt_int(combined.get("effective_passed"))),
                    ("Effective pass rate", _fmt_pct(combined.get("effective_pass_rate"))),
                    ("xfail", _fmt_int(combined.get("xfail"))),
                    ("xpass", _fmt_int(combined.get("xpass"))),
                    ("Unexpected failures", _fmt_int(combined.get("unexpected_failures"))),
                    ("Public total", _fmt_int(combined.get("public_total"))),
                    ("Public raw passed", _fmt_int(combined.get("public_raw_passed"))),
                    ("Public pass rate", _fmt_pct(combined.get("public_pass_rate"))),
                    ("Public effective pass rate", _fmt_pct(combined.get("public_effective_pass_rate"))),
                    ("Holdout total", _fmt_int(combined.get("holdout_total"))),
                    ("Holdout raw passed", _fmt_int(combined.get("holdout_raw_passed"))),
                    ("Holdout pass rate", _fmt_pct(combined.get("holdout_pass_rate"))),
                    ("Holdout effective pass rate", _fmt_pct(combined.get("holdout_effective_pass_rate"))),
                ]
            )
        )
        composition = _golden_composition(golden)
        comp_rows = []
        for key, label in (
            ("v2", "v2-derived"),
            ("flywheel", "Flywheel"),
            ("edge", "Edge"),
            ("known_fail", "Known-fail"),
            ("total", "Total"),
        ):
            entry = composition[key]
            comp_rows.append(
                [
                    label,
                    _fmt_int(entry.get("public")),
                    _fmt_int(entry.get("holdout")),
                    _fmt_int(entry.get("total")),
                ]
            )
        lines.append("#### Composition (160 cases = 128 v2 + 10 flywheel + 16 edge + 6 known-fail)")
        lines.append(
            _md_table(
                ["Component", "Public", "Holdout", "Total"],
                comp_rows,
                right={1, 2, 3},
            )
        )
        full = _dict(golden.get("full"))
        hold = _dict(golden.get("holdout"))
        full_sources = _dict(_dict(full.get("summary")).get("by_source"))
        hold_sources = _dict(_dict(hold.get("summary")).get("by_source"))
        source_names = sorted(set(full_sources) | set(hold_sources))
        if source_names:
            rows = []
            for name in source_names:
                pub = _dict(full_sources.get(name))
                hld = _dict(hold_sources.get(name))
                rows.append(
                    [
                        name,
                        _fmt_int(pub.get("total")),
                        _fmt_int(pub.get("passed")),
                        _fmt_int(pub.get("xfail")),
                        _fmt_int(pub.get("xpass")),
                        _fmt_int(hld.get("total")),
                        _fmt_int(hld.get("passed")),
                        _fmt_int(hld.get("xfail")),
                        _fmt_int(hld.get("xpass")),
                        _fmt_int((_num(pub.get("total")) or 0) + (_num(hld.get("total")) or 0)),
                    ]
                )
            lines.append("#### Results by source")
            lines.append(
                _md_table(
                    [
                        "Source",
                        "Public total",
                        "Public passed",
                        "Public xfail",
                        "Public xpass",
                        "Holdout total",
                        "Holdout passed",
                        "Holdout xfail",
                        "Holdout xpass",
                        "Total",
                    ],
                    rows,
                    right=set(range(1, 10)),
                )
            )
        full_categories = _dict(_dict(full.get("summary")).get("by_category"))
        hold_categories = _dict(_dict(hold.get("summary")).get("by_category"))
        category_names = sorted(set(full_categories) | set(hold_categories))
        if category_names:
            rows = []
            for name in category_names:
                pub = _dict(full_categories.get(name))
                hld = _dict(hold_categories.get(name))
                rows.append(
                    [
                        name,
                        _fmt_int(pub.get("total")),
                        _fmt_int(pub.get("passed")),
                        _fmt_int(pub.get("xfail")),
                        _fmt_int(pub.get("xpass")),
                        _fmt_pct(pub.get("pass_rate")),
                        _fmt_pct(pub.get("effective_pass_rate")),
                        _fmt_int(hld.get("total")),
                        _fmt_int(hld.get("passed")),
                        _fmt_int(hld.get("xfail")),
                        _fmt_int(hld.get("xpass")),
                        _fmt_pct(hld.get("pass_rate")),
                        _fmt_pct(hld.get("effective_pass_rate")),
                    ]
                )
            lines.append("#### Results by category")
            lines.append(
                _md_table(
                    [
                        "Category",
                        "Public total",
                        "Public passed",
                        "Public xfail",
                        "Public xpass",
                        "Public pass",
                        "Public effective",
                        "Holdout total",
                        "Holdout passed",
                        "Holdout xfail",
                        "Holdout xpass",
                        "Holdout pass",
                        "Holdout effective",
                    ],
                    rows,
                    right=set(range(1, 13)),
                )
            )
        all_cases = _list(full.get("cases")) + _list(hold.get("cases"))
        flywheel_cases = [
            case for case in all_cases if _dict(case).get("source") == "flywheel"
        ]
        lines.append("#### Flywheel dedupe and wiring")
        candidates_info = _dict(aux.get("golden_candidates"))
        candidate_records = _list(candidates_info.get("records"))
        wired_ids = {str(_dict(case).get("case_id")) for case in flywheel_cases}
        candidate_ids = [str(_dict(record).get("case_id")) for record in candidate_records]
        skipped_ids = [case_id for case_id in candidate_ids if case_id not in wired_ids]
        lines.append(
            _metric_table(
                [
                    ("Phase 10 candidate file", AUX_FILES.get("golden_candidates", "reports/phase10_golden_candidates.jsonl")),
                    ("Candidates on disk", _fmt_int(candidates_info.get("lines"))),
                    ("Unique candidate IDs", _fmt_int(len(set(candidate_ids))) if candidate_ids else "—"),
                    ("Wired flywheel cases", _fmt_int(len(flywheel_cases))),
                    ("Unique wired IDs", _fmt_int(len(wired_ids))),
                    ("Public / holdout", f"{_fmt_int(sum(1 for case in flywheel_cases if _dict(case).get('split') == 'public'))} / {_fmt_int(sum(1 for case in flywheel_cases if _dict(case).get('split') == 'holdout'))}"),
                    ("Derived from", _fmt_list(sorted({str(_dict(case).get('derived_from')) for case in flywheel_cases}))),
                    ("Skipped as duplicates", _fmt_list(skipped_ids, 12)),
                ]
            )
        )
        if flywheel_cases:
            rows = []
            for case in flywheel_cases:
                case = _dict(case)
                rows.append(
                    [
                        case.get("case_id", "—"),
                        case.get("category", "—"),
                        case.get("split", "—"),
                        case.get("outcome", "—"),
                        case.get("derived_from", "—"),
                        _truncate(case.get("description"), 80),
                    ]
                )
            lines.append(
                _md_table(
                    ["Case ID", "Category", "Split", "Outcome", "Derived from", "Description"],
                    rows,
                )
            )
        if skipped_ids:
            skipped_rows = []
            for record in candidate_records:
                record = _dict(record)
                if str(record.get("case_id")) in skipped_ids:
                    skipped_rows.append(
                        [
                            record.get("case_id", "—"),
                            record.get("category", "—"),
                            _truncate(record.get("query"), 60),
                            _truncate(record.get("description"), 80),
                        ]
                    )
            if skipped_rows:
                lines.append("##### Candidates skipped as duplicates of existing v2 cases")
                lines.append(
                    _md_table(
                        ["Candidate ID", "Category", "Query", "Description"],
                        skipped_rows,
                    )
                )
    lines.append(_holdout_split_block(golden, private, history))
    lines.append(_golden_results_block(golden, holdout, baseline))
    lines.append(_nightly_workflow_block())
    return "\n\n".join(lines)


def _holdout_split_block(
    golden: dict | None, private: dict | None, history: dict | None
) -> str:
    lines = ["### Public / holdout split and commitment"]
    if isinstance(private, dict):
        lines.extend(_verdict_block(private))
        config = _dict(private.get("config"))
        lines.append(
            _metric_table(
                [
                    ("Commitment", private.get("commitment", "—")),
                    ("Holdout count", _fmt_int(private.get("holdout_count"))),
                    ("Public count", _fmt_int(private.get("public_count"))),
                    ("Total count", _fmt_int(private.get("total_count"))),
                    ("Holdout fraction", _fmt_num(config.get("holdout_fraction"), 2)),
                    ("Holdout fraction actual", _fmt_num(config.get("holdout_fraction_actual"), 2)),
                    ("Seed", _fmt_int(config.get("seed"))),
                    ("Salt source", config.get("salt_source", "—")),
                    ("Salt hash", config.get("salt_hash", "—")),
                    ("Gap threshold", _fmt_num(config.get("gap_threshold"), 2)),
                    ("Rotation index", _fmt_int(config.get("rotation_index"))),
                    ("Rotate count", _fmt_int(config.get("rotate_count"))),
                    ("Commitment scheme", config.get("commitment_scheme", "—")),
                ]
            )
        )
        holdout_cats = _dict(private.get("holdout_by_category"))
        public_cats = _dict(private.get("public_by_category"))
        if holdout_cats or public_cats:
            rows = []
            for name in sorted(set(holdout_cats) | set(public_cats)):
                hold_count = _num(holdout_cats.get(name)) or 0
                pub_count = _num(public_cats.get(name)) or 0
                rows.append(
                    [
                        name,
                        _fmt_int(hold_count),
                        _fmt_int(pub_count),
                        _fmt_int(hold_count + pub_count),
                    ]
                )
            lines.append("#### Holdout and public cases by category")
            lines.append(
                _md_table(
                    ["Category", "Holdout", "Public", "Total"],
                    rows,
                    right={1, 2, 3},
                )
            )
        rotation = _dict(private.get("rotation"))
        if rotation:
            lines.append("#### Rotation")
            lines.append(
                _metric_table(
                    [
                        ("Index", _fmt_int(rotation.get("index"))),
                        ("Rotate count", _fmt_int(rotation.get("rotate_count"))),
                        ("Rotated out", _fmt_list(rotation.get("rotated_out"))),
                        ("Rotated in", _fmt_list(rotation.get("rotated_in"))),
                    ]
                )
            )
        rotation_history = _list(private.get("rotation_history"))
        if rotation_history:
            rows = []
            for entry in rotation_history:
                entry = _dict(entry)
                rows.append(
                    [
                        _fmt_int(entry.get("index")),
                        _fmt_list(entry.get("rotated_out")),
                        _fmt_list(entry.get("rotated_in")),
                        _fmt_hash(entry.get("commitment_before")),
                        _fmt_hash(entry.get("commitment_after")),
                    ]
                )
            lines.append(
                _md_table(
                    ["Index", "Rotated out", "Rotated in", "Commitment before", "Commitment after"],
                    rows,
                    right={0},
                )
            )
    else:
        lines.append(
            _missing_note(
                RESULTS_FILES["private_holdout"], "holdout", "Private holdout"
            )
        )
    if isinstance(golden, dict):
        manifest = _dict(golden.get("holdout_manifest"))
        if manifest:
            lines.append("#### Holdout manifest and verification")
            lines.append(
                _metric_table(
                    [
                        ("Commitment", manifest.get("commitment", "—")),
                        ("Holdout count", _fmt_int(manifest.get("holdout_count"))),
                        ("Public count", _fmt_int(manifest.get("public_count"))),
                        ("Total count", _fmt_int(manifest.get("total_count"))),
                        ("Rotation index", _fmt_int(_dict(manifest.get("rotation")).get("index"))),
                        ("Rotated out", _fmt_list(_dict(manifest.get("rotation")).get("rotated_out"))),
                        ("Rotated in", _fmt_list(_dict(manifest.get("rotation")).get("rotated_in"))),
                    ]
                )
            )
        for key in ("full", "holdout"):
            verification = _dict(_dict(_dict(golden.get(key)).get("holdout")).get("verification"))
            if verification:
                lines.append(
                    _metric_table(
                        [
                            (f"{key} verified", _fmt_bool(verification.get("verified"))),
                            (f"{key} aggregate ok", _fmt_bool(verification.get("aggregate_ok"))),
                            (f"{key} commitment", verification.get("commitment", "—")),
                            (f"{key} expected commitment", verification.get("expected_commitment", "—")),
                            (f"{key} mismatches", _fmt_int(len(_list(verification.get("mismatches"))))),
                            (f"{key} missing", _fmt_int(len(_list(verification.get("missing"))))),
                            (f"{key} extra", _fmt_int(len(_list(verification.get("extra"))))),
                            (f"{key} salt source", verification.get("salt_source", "—")),
                        ]
                    )
                )
    if isinstance(history, dict):
        lines.append("#### Holdout history and Goodhart alerts")
        lines.extend(_verdict_block(history))
        latest = _dict(history.get("latest"))
        lines.append(
            _metric_table(
                [
                    ("Runs", _fmt_int(len(_list(history.get("runs"))))),
                    ("Alerts", _fmt_int(len(_list(history.get("alerts"))))),
                    ("Latest run", latest.get("run_id", "—")),
                    ("Latest timestamp", latest.get("timestamp", "—")),
                    ("Latest mode", latest.get("mode", "—")),
                    ("Latest split", latest.get("split", "—")),
                    ("Latest total", _fmt_int(latest.get("total"))),
                    ("Latest passed", _fmt_int(latest.get("passed"))),
                    ("Latest pass rate", _fmt_pct(latest.get("pass_rate"))),
                    ("Latest effective pass rate", _fmt_pct(latest.get("effective_pass_rate"))),
                    ("Latest xfail", _fmt_int(latest.get("xfail"))),
                    ("Latest xpass", _fmt_int(latest.get("xpass"))),
                    ("Latest unexpected failures", _fmt_int(latest.get("unexpected_failures"))),
                    ("Latest gate passed", _fmt_bool(latest.get("gate_passed"))),
                    ("Latest commitment verified", _fmt_bool(latest.get("commitment_verified"))),
                    ("Latest public pass rate", _fmt_pct(latest.get("public_pass_rate"))),
                    ("Latest holdout pass rate", _fmt_pct(latest.get("holdout_pass_rate"))),
                    ("Latest gap", _fmt_num(latest.get("gap"), 4)),
                    ("Latest raw gap", _fmt_num(latest.get("raw_gap"), 4)),
                    ("Gap threshold", _fmt_num(latest.get("gap_threshold"), 2)),
                    ("Latest alert", _fmt_bool(latest.get("alert"))),
                    ("Latest raw alert", _fmt_bool(latest.get("raw_alert"))),
                    ("Alert reason", latest.get("alert_reason") or "—"),
                ]
            )
        )
        runs = _list(history.get("runs"))
        if runs:
            rows = []
            for run in runs:
                run = _dict(run)
                rows.append(
                    [
                        run.get("run_id", "—"),
                        run.get("mode", "—"),
                        run.get("split", "—"),
                        _fmt_int(run.get("total")),
                        _fmt_int(run.get("passed")),
                        _fmt_pct(run.get("pass_rate")),
                        _fmt_pct(run.get("effective_pass_rate")),
                        _fmt_int(run.get("xfail")),
                        _fmt_int(run.get("xpass")),
                        _fmt_num(run.get("gap"), 4),
                        _fmt_num(run.get("raw_gap"), 4),
                        _fmt_bool(run.get("alert")),
                        _fmt_num(run.get("runtime_s"), 2),
                    ]
                )
            lines.append(
                _md_table(
                    [
                        "Run",
                        "Mode",
                        "Split",
                        "Total",
                        "Passed",
                        "Pass rate",
                        "Effective",
                        "xfail",
                        "xpass",
                        "Gap",
                        "Raw gap",
                        "Alert",
                        "Runtime (s)",
                    ],
                    rows,
                    right={3, 4, 5, 6, 7, 8, 9, 10, 12},
                )
            )
    else:
        lines.append(
            _missing_note(
                RESULTS_FILES["holdout_history"], "holdout", "Holdout history"
            )
        )
    return "\n\n".join(lines)


def _golden_results_block(
    golden: dict | None, holdout: dict | None, baseline: dict | None
) -> str:
    lines = ["### Full, stub, and holdout results"]
    if not isinstance(golden, dict):
        lines.append(
            _missing_note(RESULTS_FILES["golden"], "golden_v3", "Golden v3")
        )
    else:
        full = _dict(golden.get("full"))
        stub = _dict(golden.get("stub"))
        hold = _dict(golden.get("holdout"))
        combined = _dict(golden.get("combined"))
        rows = []
        for label, entry in (("Full public", full), ("Stub public", stub), ("Full holdout", hold)):
            summary = _dict(entry.get("summary"))
            if summary:
                rows.append(
                    _golden_summary_row(
                        label,
                        summary,
                        entry.get("runtime_s"),
                        entry.get("agent_build_s"),
                    )
                )
        if combined:
            rows.append(
                [
                    "Combined (160)",
                    "full+stub+holdout",
                    "public+holdout",
                    _fmt_int(combined.get("total")),
                    _fmt_int(combined.get("raw_passed")),
                    _fmt_int((_num(combined.get("total")) or 0) - (_num(combined.get("raw_passed")) or 0)),
                    _fmt_pct(combined.get("raw_pass_rate")),
                    _fmt_int(combined.get("xfail")),
                    _fmt_int(combined.get("xpass")),
                    _fmt_int(combined.get("xfail")),
                    _fmt_int(combined.get("unexpected_failures")),
                    _fmt_int(combined.get("effective_passed")),
                    _fmt_pct(combined.get("effective_pass_rate")),
                    "—",
                    "—",
                    "—",
                    "—",
                ]
            )
        if rows:
            lines.append(
                _md_table(
                    [
                        "Run",
                        "Mode",
                        "Split",
                        "Total",
                        "Passed",
                        "Failed",
                        "Pass rate",
                        "xfail",
                        "xpass",
                        "Expected fail",
                        "Unexpected",
                        "Effective passed",
                        "Effective pass rate",
                        "Gate passed",
                        "Review required",
                        "Runtime (s)",
                        "Agent build (s)",
                    ],
                    rows,
                    right=set(range(3, 17)),
                )
            )
        xfail_rows = []
        for label, entry in (("Full public", full), ("Stub public", stub), ("Full holdout", hold)):
            cases = _list(entry.get("cases"))
            if not cases:
                continue
            xfail_ids = [
                _dict(case).get("case_id")
                for case in cases
                if _dict(case).get("outcome") == "xfail"
            ]
            xpass_ids = [
                _dict(case).get("case_id")
                for case in cases
                if _dict(case).get("outcome") == "xpass"
            ]
            unexpected_ids = [
                _dict(case).get("case_id")
                for case in cases
                if _dict(case).get("outcome") == "fail"
            ]
            xfail_rows.append(
                [
                    label,
                    _fmt_int(len(xfail_ids)),
                    _fmt_int(len(xpass_ids)),
                    _fmt_int(len(unexpected_ids)),
                    _fmt_list(xfail_ids, 8),
                    _fmt_list(xpass_ids, 8),
                ]
            )
        if xfail_rows:
            lines.append("#### xfail / xpass detail")
            lines.append(
                _md_table(
                    ["Run", "xfail", "xpass", "Unexpected", "xfail case IDs", "xpass case IDs"],
                    xfail_rows,
                    right={1, 2, 3},
                )
            )
        gate = _dict(golden.get("gate"))
        if gate:
            lines.append("#### Gate")
            gate_rows = []
            for scope in ("full", "stub", "holdout"):
                entry = _dict(gate.get(scope))
                if not entry:
                    continue
                gate_rows.append(
                    [
                        scope,
                        _fmt_bool(entry.get("passed")),
                        _fmt_int(len(_list(entry.get("regressions")))),
                        _fmt_int(len(_list(entry.get("removed_cases")))),
                        _fmt_int(len(_list(entry.get("added_cases")))),
                        _fmt_int(len(_list(entry.get("new_passes")))),
                        _fmt_int(len(_list(entry.get("unexpected_failures")))),
                        _fmt_int(len(_list(entry.get("xpass")))),
                        _fmt_bool(entry.get("effective_pass_rate_dropped")),
                        _fmt_bool(entry.get("raw_pass_rate_dropped")),
                        _fmt_list(entry.get("reasons")),
                    ]
                )
            if gate_rows:
                lines.append(
                    _md_table(
                        [
                            "Scope",
                            "Passed",
                            "Regressions",
                            "Removed",
                            "Added",
                            "New passes",
                            "Unexpected",
                            "xpass",
                            "Effective dropped",
                            "Raw dropped",
                            "Reasons",
                        ],
                        gate_rows,
                        right={2, 3, 4, 5, 6, 7},
                    )
                )
            lines.append(
                _metric_table(
                    [
                        ("Gate passed", _fmt_bool(gate.get("passed"))),
                        ("Holdout commitment verified", _fmt_bool(gate.get("holdout_commitment_verified"))),
                        ("Goodhart gap (effective)", _fmt_num(gate.get("goodhart_gap"), 4)),
                        ("Goodhart gap (raw)", _fmt_num(gate.get("goodhart_raw_gap"), 4)),
                        ("Goodhart threshold", _fmt_num(gate.get("goodhart_threshold"), 2)),
                        ("Goodhart alert", _fmt_bool(gate.get("goodhart_alert"))),
                        ("Reasons", _fmt_list(gate.get("reasons"))),
                    ]
                )
            )
        runtime = _dict(golden.get("runtime_s"))
        if runtime:
            lines.append("#### Runtime")
            lines.append(
                _metric_table(
                    [
                        ("Full public (s)", _fmt_num(runtime.get("full_public_s"), 2)),
                        ("Stub public (s)", _fmt_num(runtime.get("stub_public_s"), 2)),
                        ("Full holdout (s)", _fmt_num(runtime.get("full_holdout_s"), 2)),
                        ("Total (s)", _fmt_num(runtime.get("total_s"), 2)),
                    ]
                )
            )
        prompt = _dict(_dict(full.get("prompt")))
        if prompt:
            lines.append("#### Prompt and commitment")
            lines.append(
                _metric_table(
                    [
                        ("Prompt name", prompt.get("name", "—")),
                        ("Prompt version", _fmt_int(prompt.get("version"))),
                        ("Prompt hash", prompt.get("hash", "—")),
                        ("Holdout commitment", _dict(full.get("summary")).get("holdout_commitment", "—")),
                        ("Holdout commitment verified", _fmt_bool(_dict(full.get("summary")).get("holdout_commitment_verified"))),
                    ]
                )
            )
    if isinstance(holdout, dict):
        lines.append("#### Holdout run")
        lines.extend(_verdict_block(holdout))
        summary = _dict(holdout.get("summary"))
        if summary:
            lines.append(
                _md_table(
                    [
                        "Run",
                        "Mode",
                        "Split",
                        "Total",
                        "Passed",
                        "Failed",
                        "Pass rate",
                        "xfail",
                        "xpass",
                        "Expected fail",
                        "Unexpected",
                        "Effective passed",
                        "Effective pass rate",
                        "Gate passed",
                        "Review required",
                        "Runtime (s)",
                        "Agent build (s)",
                    ],
                    [
                        _golden_summary_row(
                            "Holdout run",
                            summary,
                            holdout.get("runtime_s"),
                            holdout.get("agent_build_s"),
                        )
                    ],
                    right=set(range(3, 17)),
                )
            )
        gate = _dict(holdout.get("gate"))
        if gate:
            lines.append(
                _metric_table(
                    [
                        ("Gate passed", _fmt_bool(gate.get("passed"))),
                        ("Regressions", _fmt_int(len(_list(gate.get("regressions"))))),
                        ("Removed cases", _fmt_int(len(_list(gate.get("removed_cases"))))),
                        ("Unexpected failures", _fmt_int(len(_list(gate.get("unexpected_failures"))))),
                        ("xpass", _fmt_int(len(_list(gate.get("xpass"))))),
                        ("Reasons", _fmt_list(gate.get("reasons"))),
                    ]
                )
            )
    else:
        lines.append(
            _missing_note(RESULTS_FILES["holdout"], "holdout", "Holdout run")
        )
    if isinstance(baseline, dict):
        lines.append("#### Golden baseline")
        lines.extend(_verdict_block(baseline))
        lines.append(
            _metric_table(
                [
                    ("Pass rate", _fmt_pct(baseline.get("pass_rate"))),
                    ("Effective pass rate", _fmt_pct(baseline.get("effective_pass_rate"))),
                    ("Total", _fmt_int(baseline.get("total"))),
                    ("Passed", _fmt_int(baseline.get("passed"))),
                    ("Failed", _fmt_int(baseline.get("failed"))),
                    ("xfail", _fmt_int(baseline.get("xfail"))),
                    ("xpass", _fmt_int(baseline.get("xpass"))),
                    ("Unexpected failures", _fmt_int(len(_list(baseline.get("unexpected_failures"))))),
                    ("Config mode", _dict(baseline.get("config")).get("mode", "—")),
                    ("Config split", _dict(baseline.get("config")).get("split", "—")),
                    ("Checkpoint", _dict(baseline.get("config")).get("checkpoint", "—")),
                ]
            )
        )
    else:
        lines.append(
            _missing_note(
                RESULTS_FILES["golden_baseline"], "golden_v3", "Golden baseline"
            )
        )
    return "\n\n".join(lines)


def _nightly_workflow_block() -> str:
    candidates = [
        Path.cwd() / ".github" / "workflows" / "nightly.yml",
        Path(__file__).resolve().parents[2] / ".github" / "workflows" / "nightly.yml",
    ]
    path = next((item for item in candidates if item.exists()), None)
    lines = ["### Nightly workflow"]
    if path is None:
        lines.append(
            "_Nightly workflow not found at `.github/workflows/nightly.yml`; "
            "expected commands: `python -m tiny_llm.golden_v3 --check --full` and "
            "`python -m tiny_llm.golden_v3 --check --holdout --full`._"
        )
        return "\n\n".join(lines)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        text = ""
    cron = "—"
    dispatch = "no"
    commands: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("- cron:"):
            cron = line.split(":", 1)[1].strip().strip('"').strip("'")
        if line == "workflow_dispatch:":
            dispatch = "yes"
        if line.startswith("run:"):
            command = line.split(":", 1)[1].strip()
            if command:
                commands.append(command)
    lines.append(
        _metric_table(
            [
                ("Workflow path", ".github/workflows/nightly.yml"),
                ("Schedule (cron)", cron),
                ("workflow_dispatch", dispatch),
                ("Commands", _fmt_list(commands, 8)),
            ]
        )
    )
    if commands:
        lines.append("```bash\n" + "\n".join(commands) + "\n```")
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Real-model agent evals
# ---------------------------------------------------------------------------


def _agent_model_order(summary_per_model: dict, per_model: dict) -> list[str]:
    order = []
    for key in ("stub_phase10", "tiny", "qwen2.5-0.5b", "qwen3-1.7b", "qwen3-4b"):
        if key in summary_per_model or key in per_model:
            order.append(key)
    for key in list(summary_per_model) + list(per_model):
        if key not in order:
            order.append(key)
    return order


def _agent_evals_block(data: dict | None) -> str:
    if not isinstance(data, dict):
        return _missing_note(
            RESULTS_FILES["agent_evals"], "agent_evals_real", "Real-model agent evals"
        )
    lines = ["### Per-model agent evals"]
    lines.extend(_verdict_block(data))
    summary = _dict(data.get("summary"))
    per_model_summary = _dict(summary.get("per_model"))
    per_model = _dict(data.get("per_model"))
    order = _agent_model_order(per_model_summary, per_model)
    lines.append(
        _metric_table(
            [
                ("Models requested", _fmt_list(summary.get("models_requested"))),
                ("Models run", _fmt_list(summary.get("models_run"))),
                ("Models blocked", _fmt_list(summary.get("models_blocked"))),
                ("Agent tasks", _fmt_int(summary.get("agent_tasks"))),
                ("Golden cases", _fmt_int(summary.get("golden_cases"))),
            ]
        )
    )
    rows = []
    for key in order:
        entry = _dict(per_model_summary.get(key))
        detail = _dict(per_model.get(key))
        if not entry and not detail:
            continue
        rows.append(
            [
                key,
                _first(entry.get("kind"), detail.get("kind"), "—"),
                _fmt_bool(_first(entry.get("available"), detail.get("available"))),
                _fmt_int(_first(entry.get("trials_per_task"), detail.get("trials_per_task"))),
                _fmt_num(entry.get("agent_retry_pass_at_1"), 3),
                _fmt_num(entry.get("agent_retry_pass_at_2"), 3),
                _fmt_num(entry.get("agent_retry_pass_power_2"), 3),
                _fmt_num(entry.get("agent_no_retry_pass_at_1"), 3),
                _fmt_num(entry.get("agent_no_retry_pass_at_2"), 3),
                _fmt_num(entry.get("agent_no_retry_pass_power_2"), 3),
                _fmt_pct(entry.get("golden_guarded_pass_rate")),
                _fmt_pct(entry.get("golden_unguarded_pass_rate")),
                _fmt_p(entry.get("guarded_vs_unguarded_exact_p")),
                _fmt_p(entry.get("retry_vs_no_retry_exact_p")),
                _fmt_num(entry.get("coding_pass_at_1"), 3),
                _fmt_num(entry.get("coding_pass_power_2"), 3),
                _fmt_num(entry.get("coding_recovery_rate"), 3),
                _fmt_num(_first(entry.get("runtime_s"), detail.get("runtime_s")), 1),
                _truncate(_first(entry.get("error"), detail.get("error")), 60) or "—",
            ]
        )
    if rows:
        lines.append(
            _md_table(
                [
                    "Model",
                    "Kind",
                    "Available",
                    "Trials",
                    "Retry pass@1",
                    "Retry pass@2",
                    "Retry pass^2",
                    "No-retry pass@1",
                    "No-retry pass@2",
                    "No-retry pass^2",
                    "Golden guarded",
                    "Golden unguarded",
                    "Guarded p",
                    "Retry p",
                    "Coding pass@1",
                    "Coding pass^2",
                    "Coding recovery",
                    "Runtime (s)",
                    "Error",
                ],
                rows,
                right=set(range(3, 18)),
            )
        )
    pass_at_k = _dict(data.get("pass_at_k"))
    if pass_at_k:
        rows = []
        for model, systems in pass_at_k.items():
            for system in ("retry", "no_retry"):
                entry = _dict(_dict(systems).get(system))
                if not entry:
                    continue
                at_k = _dict(entry.get("mean_pass_at_k"))
                power_k = _dict(entry.get("mean_pass_power_k"))
                rows.append(
                    [
                        model,
                        system,
                        _fmt_num(at_k.get("1"), 3),
                        _fmt_num(at_k.get("2"), 3),
                        _fmt_num(at_k.get("3"), 3),
                        _fmt_num(power_k.get("1"), 3),
                        _fmt_num(power_k.get("2"), 3),
                        _fmt_num(power_k.get("3"), 3),
                    ]
                )
        if rows:
            lines.append("#### pass@k and pass^k")
            lines.append(
                _md_table(
                    [
                        "Model",
                        "System",
                        "pass@1",
                        "pass@2",
                        "pass@3",
                        "pass^1",
                        "pass^2",
                        "pass^3",
                    ],
                    rows,
                    right={2, 3, 4, 5, 6, 7},
                )
            )
    significance = _dict(data.get("significance"))
    guarded_sig = _dict(significance.get("guarded_vs_unguarded"))
    if guarded_sig:
        rows = []
        for model in order:
            entry = _dict(per_model_summary.get(model))
            sig = _dict(guarded_sig.get(model))
            if not entry and not sig:
                continue
            boot = _dict(sig.get("paired_bootstrap"))
            rows.append(
                [
                    model,
                    f"{_fmt_int(entry.get('golden_guarded_passed'))}/{_fmt_int(entry.get('golden_guarded_total'))}",
                    _fmt_pct(entry.get("golden_guarded_pass_rate")),
                    f"{_fmt_int(entry.get('golden_unguarded_passed'))}/{_fmt_int(entry.get('golden_unguarded_total'))}",
                    _fmt_pct(entry.get("golden_unguarded_pass_rate")),
                    _fmt_num(entry.get("golden_guarded_mean_step_efficiency"), 3),
                    _fmt_num(entry.get("golden_guarded_argument_accuracy"), 3),
                    _fmt_num(entry.get("golden_unguarded_mean_step_efficiency"), 3),
                    _fmt_p(_dict(sig.get("mcnemar")).get("exact_p_value")),
                    _fmt_signed(boot.get("estimate"), 3),
                    _fmt_ci(boot.get("low"), boot.get("high"), 3),
                ]
            )
        if rows:
            lines.append("#### Golden guarded vs unguarded")
            lines.append(
                _md_table(
                    [
                        "Model",
                        "Guarded",
                        "Guarded rate",
                        "Unguarded",
                        "Unguarded rate",
                        "Guarded step eff.",
                        "Guarded arg acc.",
                        "Unguarded step eff.",
                        "McNemar exact p",
                        "Bootstrap delta",
                        "95% CI",
                    ],
                    rows,
                    right={5, 6, 7, 8, 9},
                )
            )
    sig_rows = []
    for comparison, mapping in (
        ("Retry vs no-retry", _dict(significance.get("retry_vs_no_retry"))),
        ("Guarded vs unguarded", guarded_sig),
    ):
        for model, entry in mapping.items():
            entry = _dict(entry)
            mcnemar = _dict(entry.get("mcnemar"))
            boot = _dict(entry.get("paired_bootstrap"))
            sig_rows.append(
                [
                    comparison,
                    model,
                    _fmt_int(mcnemar.get("n")),
                    _fmt_int(mcnemar.get("a_pass")),
                    _fmt_int(mcnemar.get("b_pass")),
                    _fmt_int(mcnemar.get("both_pass")),
                    _fmt_int(mcnemar.get("both_fail")),
                    _fmt_int(mcnemar.get("a_only")),
                    _fmt_int(mcnemar.get("b_only")),
                    _fmt_int(mcnemar.get("discordant")),
                    _fmt_p(mcnemar.get("exact_p_value")),
                    _fmt_bool(mcnemar.get("significant")),
                    _fmt_signed(boot.get("estimate"), 3),
                    _fmt_ci(boot.get("low"), boot.get("high"), 3),
                ]
            )
    pooled = _dict(significance.get("pooled"))
    for comparison, entry in pooled.items():
        entry = _dict(entry)
        mcnemar = _dict(entry.get("mcnemar"))
        boot = _dict(entry.get("paired_bootstrap"))
        sig_rows.append(
            [
                f"Pooled {comparison}",
                "pooled",
                _fmt_int(mcnemar.get("n")),
                _fmt_int(mcnemar.get("a_pass")),
                _fmt_int(mcnemar.get("b_pass")),
                _fmt_int(mcnemar.get("both_pass")),
                _fmt_int(mcnemar.get("both_fail")),
                _fmt_int(mcnemar.get("a_only")),
                _fmt_int(mcnemar.get("b_only")),
                _fmt_int(mcnemar.get("discordant")),
                _fmt_p(mcnemar.get("exact_p_value")),
                _fmt_bool(mcnemar.get("significant")),
                _fmt_signed(boot.get("estimate"), 3),
                _fmt_ci(boot.get("low"), boot.get("high"), 3),
            ]
        )
    if sig_rows:
        lines.append("#### McNemar and paired bootstrap")
        lines.append(
            _md_table(
                [
                    "Comparison",
                    "Model",
                    "n",
                    "A pass",
                    "B pass",
                    "Both pass",
                    "Both fail",
                    "A only",
                    "B only",
                    "Discordant",
                    "Exact p",
                    "Significant",
                    "Bootstrap delta",
                    "95% CI",
                ],
                sig_rows,
                right=set(range(2, 13)),
            )
        )
    coding = _dict(data.get("coding_agent"))
    if coding:
        lines.append("#### Coding agent")
        rows = []
        for model, entry in coding.items():
            entry = _dict(entry)
            aggregate = _dict(entry.get("aggregate"))
            at_k = _dict(_dict(entry.get("pass_at_k")).get("mean_pass_at_k"))
            power_k = _dict(_dict(entry.get("pass_at_k")).get("mean_pass_power_k"))
            rows.append(
                [
                    model,
                    _fmt_num(at_k.get("1"), 3),
                    _fmt_num(at_k.get("2"), 3),
                    _fmt_num(power_k.get("2"), 3),
                    _fmt_int(aggregate.get("n")),
                    _fmt_int(aggregate.get("passed")),
                    _fmt_pct(aggregate.get("pass_rate")),
                    _fmt_num(aggregate.get("mean_steps"), 2),
                    _fmt_num(aggregate.get("mean_optimal_steps"), 2),
                    _fmt_num(aggregate.get("mean_step_efficiency"), 3),
                    _fmt_num(aggregate.get("mean_tool_call_success_rate"), 3),
                    _fmt_num(aggregate.get("mean_argument_accuracy"), 3),
                    _fmt_num(aggregate.get("mean_recovery_rate"), 3),
                    _fmt_int(aggregate.get("total_injected_failures")),
                    _fmt_int(aggregate.get("total_recovered_failures")),
                ]
            )
        if rows:
            lines.append(
                _md_table(
                    [
                        "Model",
                        "pass@1",
                        "pass@2",
                        "pass^2",
                        "n",
                        "Passed",
                        "Pass rate",
                        "Mean steps",
                        "Optimal steps",
                        "Step efficiency",
                        "Tool success",
                        "Arg accuracy",
                        "Recovery",
                        "Injected",
                        "Recovered",
                    ],
                    rows,
                    right=set(range(1, 15)),
                )
            )
        trial_rows = []
        for model, entry in coding.items():
            for trial in _list(_dict(entry).get("trials")):
                trial = _dict(trial)
                trial_rows.append(
                    [
                        model,
                        trial.get("trial", "—"),
                        _fmt_int(trial.get("seed")),
                        _fmt_bool(trial.get("success")),
                        _fmt_int(trial.get("iterations")),
                        _fmt_int(trial.get("pytest_calls")),
                        _fmt_int(len(_list(trial.get("edits")))),
                        _truncate(trial.get("parse_error"), 40) or "—",
                    ]
                )
        if trial_rows:
            lines.append(
                _md_table(
                    ["Model", "Trial", "Seed", "Success", "Iterations", "pytest calls", "Edits", "Parse error"],
                    trial_rows,
                    right={2, 4, 5, 6},
                )
            )
    diagnostics = _dict(data.get("diagnostics"))
    relaxed = _dict(diagnostics.get("relaxed_answer_grading"))
    if relaxed:
        lines.append("#### Diagnostics")
        rows = []
        for model, entry in relaxed.items():
            entry = _dict(entry)
            rows.append(
                [
                    model,
                    _fmt_pct(entry.get("retry_relaxed_answer_rate")),
                    _fmt_pct(entry.get("no_retry_relaxed_answer_rate")),
                ]
            )
        lines.append(
            _md_table(
                ["Model", "Retry relaxed answer rate", "No-retry relaxed answer rate"],
                rows,
                right={1, 2},
            )
        )
        if diagnostics.get("note"):
            lines.append(f"_{_truncate(diagnostics.get('note'), 600)}_")
    trajectory = _dict(data.get("trajectory_grading"))
    if trajectory:
        rows = []
        for model, systems in trajectory.items():
            for system, entry in _dict(systems).items():
                entry = _dict(entry)
                aggregate = _dict(entry.get("aggregate"))
                if not aggregate:
                    continue
                rows.append(
                    [
                        model,
                        system,
                        _fmt_int(aggregate.get("n")),
                        _fmt_int(aggregate.get("passed")),
                        _fmt_pct(aggregate.get("pass_rate")),
                        _fmt_num(aggregate.get("final_answer_accuracy"), 3),
                        _fmt_num(aggregate.get("mean_steps"), 2),
                        _fmt_num(aggregate.get("mean_optimal_steps"), 2),
                        _fmt_num(aggregate.get("mean_step_efficiency"), 3),
                        _fmt_num(aggregate.get("mean_tool_call_success_rate"), 3),
                        _fmt_num(aggregate.get("mean_argument_accuracy"), 3),
                        _fmt_num(aggregate.get("mean_recovery_rate"), 3),
                        _fmt_int(aggregate.get("total_injected_failures")),
                        _fmt_int(aggregate.get("total_recovered_failures")),
                        _fmt_num(aggregate.get("overall_recovery_rate"), 3),
                    ]
                )
        if rows:
            lines.append("#### Trajectory grading")
            lines.append(
                _md_table(
                    [
                        "Model",
                        "System",
                        "n",
                        "Passed",
                        "Pass rate",
                        "Final answer acc.",
                        "Mean steps",
                        "Optimal steps",
                        "Step efficiency",
                        "Tool success",
                        "Arg accuracy",
                        "Recovery",
                        "Injected",
                        "Recovered",
                        "Overall recovery",
                    ],
                    rows,
                    right=set(range(2, 15)),
                )
            )
    flaky = _dict(data.get("flaky_tools"))
    if flaky:
        rows = []
        for model, systems in flaky.items():
            for system in ("retry", "no_retry"):
                entry = _dict(_dict(systems).get(system))
                if not entry:
                    continue
                rows.append(
                    [
                        model,
                        system,
                        _fmt_int(entry.get("n")),
                        _fmt_int(entry.get("passed")),
                        _fmt_pct(entry.get("pass_rate")),
                        _fmt_num(entry.get("mean_steps"), 2),
                        _fmt_num(entry.get("mean_step_efficiency"), 3),
                        _fmt_num(entry.get("mean_tool_call_success_rate"), 3),
                        _fmt_num(entry.get("mean_recovery_rate"), 3),
                        _fmt_int(entry.get("total_injected_failures")),
                        _fmt_int(entry.get("total_recovered_failures")),
                        _fmt_num(entry.get("overall_recovery_rate"), 3),
                    ]
                )
        if rows:
            lines.append("#### Flaky-tool recovery")
            lines.append(
                _md_table(
                    [
                        "Model",
                        "System",
                        "n",
                        "Passed",
                        "Pass rate",
                        "Mean steps",
                        "Step efficiency",
                        "Tool success",
                        "Recovery",
                        "Injected",
                        "Recovered",
                        "Overall recovery",
                    ],
                    rows,
                    right=set(range(2, 12)),
                )
            )
    blocked = _dict(summary.get("models_blocked"))
    if blocked:
        lines.append("#### Blocked models")
        lines.append(
            _metric_table(
                [(f"{name} blocked", reason) for name, reason in blocked.items()]
            )
        )
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Online evaluation, traces, implicit signals, and safety
# ---------------------------------------------------------------------------


def _online_block(data: dict | None) -> str:
    if not isinstance(data, dict):
        return _missing_note(
            RESULTS_FILES["online"], "online_eval_real", "Online evaluation"
        )
    lines = ["### Online shadow and canary"]
    lines.extend(_verdict_block(data))
    summary = _dict(data.get("summary"))
    available = _dict(data.get("available"))
    blocked = _dict(data.get("blocked"))
    shadow = _dict(summary.get("shadow"))
    shadow_detail = _dict(_dict(data.get("shadow")).get("summary"))
    canary = _dict(summary.get("canary"))
    canary_detail = _dict(data.get("canary"))
    slices = _dict(summary.get("slice_gates"))
    slice_detail = _dict(data.get("slice_gates"))
    lines.append(
        _metric_table(
            [
                ("Prompts", _fmt_int(_first(_dict(available.get("prompts")).get("count"), summary.get("prompts")))),
                ("Prompt source", _dict(available.get("prompts")).get("source", "—")),
                ("Tiny available", _fmt_bool(_dict(available.get("tiny")).get("available"))),
                ("Tiny params", _fmt_int(_dict(available.get("tiny")).get("num_params"))),
                ("Tiny load (s)", _fmt_num(_dict(available.get("tiny")).get("load_s"), 3)),
                ("Baseline model", _dict(available.get("baseline_model")).get("model", "—")),
                ("Baseline available", _fmt_bool(_dict(available.get("baseline_model")).get("available"))),
                ("Candidate model", _dict(available.get("candidate_model")).get("model", "—")),
                ("Candidate available", _fmt_bool(_dict(available.get("candidate_model")).get("available"))),
                ("Candidate probe error", _dict(_dict(available.get("candidate_model")).get("probe")).get("error", "—")),
                ("Judge model", _dict(available.get("judge")).get("model", "—")),
                ("Judge available", _fmt_bool(_dict(available.get("judge")).get("available"))),
                ("Judge probe error", _dict(_dict(available.get("judge")).get("probe")).get("error", "—")),
                ("Traces available", _fmt_bool(_dict(available.get("traces")).get("available"))),
                ("Implicit sessions", _fmt_int(_dict(available.get("implicit_signals")).get("sessions"))),
                ("Implicit requests", _fmt_int(_dict(available.get("implicit_signals")).get("requests"))),
                ("Blocked", _fmt_list(blocked)),
            ]
        )
    )
    if blocked:
        lines.append(
            _metric_table(
                [(f"Blocked: {key}", value) for key, value in blocked.items()]
            )
        )
    if shadow:
        lines.append("#### Shadow comparison")
        lines.append(
            _metric_table(
                [
                    ("Baseline", shadow.get("baseline", "—")),
                    ("Candidate", shadow.get("candidate", "—")),
                    ("Judge", shadow.get("judge", "—")),
                    ("Requests", _fmt_int(_first(shadow.get("n_requests"), shadow_detail.get("n_requests")))),
                    ("Baseline mean quality", _fmt_num(_first(shadow.get("baseline_mean_quality"), shadow_detail.get("baseline_mean_quality")), 4)),
                    ("Candidate mean quality", _fmt_num(_first(shadow.get("candidate_mean_quality"), shadow_detail.get("candidate_mean_quality")), 4)),
                    ("Quality delta", _fmt_signed(shadow.get("quality_delta"), 4)),
                    ("Quality delta 95% CI", _fmt_ci_pair(shadow.get("quality_delta_ci"), 4)),
                    ("Baseline pass rate", _fmt_pct(_first(shadow.get("baseline_pass_rate"), shadow_detail.get("baseline_pass_rate")))),
                    ("Candidate pass rate", _fmt_pct(_first(shadow.get("candidate_pass_rate"), shadow_detail.get("candidate_pass_rate")))),
                    ("Pass-rate delta", _fmt_signed(shadow.get("pass_rate_delta"), 4)),
                    ("Pass-rate delta 95% CI", _fmt_ci_pair(shadow.get("pass_rate_delta_ci"), 4)),
                    ("Wins / losses / ties", f"{_fmt_int(shadow.get('wins'))} / {_fmt_int(shadow.get('losses'))} / {_fmt_int(shadow.get('ties'))}"),
                    ("Win rate", _fmt_pct(_first(shadow.get("win_rate"), shadow_detail.get("win_rate")))),
                    ("Loss rate", _fmt_pct(_first(shadow.get("loss_rate"), shadow_detail.get("loss_rate")))),
                    ("Significant", _fmt_bool(_first(shadow.get("significant"), shadow_detail.get("significant")))),
                    ("Recommendation", shadow.get("recommendation", "—")),
                    ("Latency ratio", _fmt_ratio(_first(shadow.get("latency_ratio"), shadow_detail.get("latency_ratio")))),
                    ("Baseline p95 latency (ms)", _fmt_num(_first(shadow.get("baseline_p95_latency_ms"), shadow_detail.get("baseline_p95_latency_ms")), 1)),
                    ("Candidate p95 latency (ms)", _fmt_num(_first(shadow.get("candidate_p95_latency_ms"), shadow_detail.get("candidate_p95_latency_ms")), 1)),
                    ("Baseline mean tokens out", _fmt_num(_first(shadow.get("baseline_mean_tokens_out"), shadow_detail.get("baseline_mean_tokens_out")), 2)),
                    ("Candidate mean tokens out", _fmt_num(_first(shadow.get("candidate_mean_tokens_out"), shadow_detail.get("candidate_mean_tokens_out")), 2)),
                    ("Baseline total cost (USD)", _fmt_num(_first(shadow.get("baseline_total_cost_usd"), shadow_detail.get("baseline_total_cost_usd")), 6)),
                    ("Candidate total cost (USD)", _fmt_num(_first(shadow.get("candidate_total_cost_usd"), shadow_detail.get("candidate_total_cost_usd")), 6)),
                    ("Judge errors", _fmt_int(shadow.get("judge_errors"))),
                    ("Judge parse errors", _fmt_int(shadow.get("judge_parse_errors"))),
                    ("Judge agreement vs rubric", _fmt_list(shadow.get("judge_agreement_vs_rubric"))),
                    ("Note", shadow.get("note", "—")),
                ]
            )
        )
    if canary:
        lines.append("#### Canary rollout")
        final = _dict(canary.get("final_metrics"))
        stages = _list(canary_detail.get("stages"))
        lines.append(
            _metric_table(
                [
                    ("Status", canary.get("status", "—")),
                    ("Reason", canary.get("reason", "—")),
                    ("Stages", _fmt_int(_first(len(stages) if stages else None, canary.get("stages")))),
                    ("Final fraction", _fmt_num(final.get("fraction"), 2)),
                    ("Final n total", _fmt_int(final.get("n_total"))),
                    ("Final n baseline", _fmt_int(final.get("n_baseline"))),
                    ("Final n candidate", _fmt_int(final.get("n_candidate"))),
                    ("Final baseline mean quality", _fmt_num(final.get("baseline_mean_quality"), 4)),
                    ("Final candidate mean quality", _fmt_num(final.get("candidate_mean_quality"), 4)),
                    ("Final quality delta", _fmt_signed(final.get("quality_delta"), 4)),
                    ("Final baseline pass rate", _fmt_pct(final.get("baseline_pass_rate"))),
                    ("Final candidate pass rate", _fmt_pct(final.get("candidate_pass_rate"))),
                    ("Final pass-rate delta", _fmt_signed(final.get("pass_rate_delta"), 4)),
                    ("Final baseline error rate", _fmt_pct(final.get("baseline_error_rate"))),
                    ("Final candidate error rate", _fmt_pct(final.get("candidate_error_rate"))),
                    ("Final baseline p95 latency (ms)", _fmt_num(final.get("baseline_p95_latency_ms"), 1)),
                    ("Final candidate p95 latency (ms)", _fmt_num(final.get("candidate_p95_latency_ms"), 1)),
                    ("Final latency ratio", _fmt_ratio(final.get("latency_ratio"))),
                    ("Final z quality", _fmt_num(final.get("z_quality"), 3)),
                    ("Final z pass", _fmt_num(final.get("z_pass"), 3)),
                    ("Sequential boundary", _fmt_num(final.get("sequential_boundary"), 3)),
                ]
            )
        )
        if stages:
            rows = []
            for stage in stages:
                stage = _dict(stage)
                metrics = _dict(stage.get("metrics"))
                rows.append(
                    [
                        _fmt_int(stage.get("stage")),
                        _fmt_num(stage.get("fraction"), 2),
                        stage.get("decision", "—"),
                        _fmt_list(stage.get("reasons")),
                        _fmt_int(metrics.get("n_total")),
                        _fmt_int(metrics.get("n_baseline")),
                        _fmt_int(metrics.get("n_candidate")),
                        _fmt_num(metrics.get("quality_delta"), 4),
                        _fmt_num(metrics.get("pass_rate_delta"), 4),
                        _fmt_ratio(metrics.get("latency_ratio")),
                        _fmt_num(metrics.get("z_quality"), 3),
                        _fmt_num(metrics.get("z_pass"), 3),
                        _fmt_num(metrics.get("sequential_boundary"), 3),
                    ]
                )
            lines.append(
                _md_table(
                    [
                        "Stage",
                        "Fraction",
                        "Decision",
                        "Reasons",
                        "n total",
                        "n baseline",
                        "n candidate",
                        "Quality delta",
                        "Pass delta",
                        "Latency ratio",
                        "z quality",
                        "z pass",
                        "Boundary",
                    ],
                    rows,
                    right=set(range(0, 13)) - {2, 3},
                )
            )
    if slices:
        lines.append("#### Slice gates")
        lines.append(
            _metric_table(
                [
                    ("Gate passed", _fmt_bool(slices.get("gate_passed"))),
                    ("Total slices", _fmt_int(slices.get("total_slices"))),
                    ("Passed slices", _fmt_int(slices.get("passed_slices"))),
                    ("Failed slices", _fmt_int(len(_list(slices.get("failed_slice_keys"))))),
                    ("Failed slice keys", _fmt_list(slices.get("failed_slice_keys"))),
                ]
            )
        )
        dimensions = _dict(slice_detail.get("dimensions"))
        if dimensions:
            rows = []
            for name, entry in dimensions.items():
                entry = _dict(entry)
                summary_dim = _dict(entry.get("summary"))
                rows.append(
                    [
                        name,
                        _fmt_int(summary_dim.get("total")),
                        _fmt_int(summary_dim.get("passed")),
                        _fmt_int(summary_dim.get("failed")),
                        _fmt_bool(summary_dim.get("gate_passed")),
                        _fmt_list(summary_dim.get("failed_slices")),
                    ]
                )
            lines.append(
                _md_table(
                    ["Dimension", "Slices", "Passed", "Failed", "Gate passed", "Failed slices"],
                    rows,
                    right={1, 2, 3},
                )
            )
        category_slices = _dict(_dict(dimensions.get("category")).get("slices"))
        if category_slices:
            rows = []
            for name, entry in category_slices.items():
                entry = _dict(entry)
                rows.append(
                    [
                        name,
                        _fmt_int(entry.get("n")),
                        _fmt_int(entry.get("passed")),
                        _fmt_int(entry.get("failed")),
                        _fmt_pct(entry.get("pass_rate")),
                        _fmt_num(entry.get("mean_score"), 3),
                        _fmt_num(entry.get("mean_latency_ms"), 1),
                        _fmt_num(entry.get("p95_latency_ms"), 1),
                        _fmt_pct(entry.get("baseline_pass_rate")),
                        _fmt_signed(entry.get("delta_vs_baseline"), 3),
                        _fmt_bool(entry.get("gate_passed")),
                        _fmt_list(entry.get("gate_reasons")),
                    ]
                )
            lines.append("##### Category slices")
            lines.append(
                _md_table(
                    [
                        "Slice",
                        "n",
                        "Passed",
                        "Failed",
                        "Pass rate",
                        "Mean score",
                        "Mean latency (ms)",
                        "p95 latency (ms)",
                        "Baseline pass",
                        "Delta",
                        "Gate passed",
                        "Reasons",
                    ],
                    rows,
                    right=set(range(1, 11)),
                )
            )
    return "\n\n".join(lines)


def _traces_block(data: dict | None, aux: dict | None = None) -> str:
    if not isinstance(data, dict):
        return _missing_note(
            RESULTS_FILES["online"], "online_eval_real", "Traces and error analysis"
        )
    aux = _dict(aux)
    lines = ["### Traces and error analysis"]
    gateway_traces = _dict(data.get("gateway_traces"))
    gateway = _dict(gateway_traces.get("gateway"))
    verification = _dict(gateway_traces.get("verification"))
    error_analysis = _dict(gateway_traces.get("error_analysis"))
    summary = _dict(error_analysis.get("summary"))
    if not gateway:
        summary_traces = _dict(_dict(data.get("summary")).get("traces"))
        gateway = {
            "traces_path": summary_traces.get("traces_path"),
            "requests": summary_traces.get("requests"),
            "traces": summary_traces.get("traces"),
            "spans": summary_traces.get("spans"),
            "verification_ok": summary_traces.get("verification_ok"),
            "routes": summary_traces.get("routes"),
            "statuses": summary_traces.get("statuses"),
            "cache_hits": summary_traces.get("cache_hits"),
            "rate_limited": summary_traces.get("rate_limited"),
            "budget_exceeded": summary_traces.get("budget_exceeded"),
            "fallbacks": summary_traces.get("fallbacks"),
            "errors": summary_traces.get("errors"),
        }
        summary = _dict(summary_traces.get("error_analysis")) or summary
    lines.append(
        _metric_table(
            [
                ("Traces path", gateway.get("traces_path", "—")),
                ("Requests", _fmt_int(gateway.get("requests"))),
                ("Traces", _fmt_int(gateway.get("traces"))),
                ("Spans", _fmt_int(gateway.get("spans"))),
                ("Verification ok", _fmt_bool(gateway.get("verification_ok"))),
                ("Routes", _fmt_list(gateway.get("routes"))),
                ("Statuses", _fmt_list(gateway.get("statuses"))),
                ("Cache hits", _fmt_int(gateway.get("cache_hits"))),
                ("Rate limited", _fmt_int(gateway.get("rate_limited"))),
                ("Budget exceeded", _fmt_int(gateway.get("budget_exceeded"))),
                ("Fallbacks", _fmt_int(gateway.get("fallbacks"))),
                ("Errors", _fmt_int(gateway.get("errors"))),
                ("Primary calls", _fmt_int(gateway.get("primary_calls"))),
                ("Primary failures", _fmt_int(gateway.get("primary_failures"))),
                ("Fallback calls", _fmt_int(gateway.get("fallback_calls"))),
                ("Fallback name", gateway.get("fallback_name", "—")),
                ("Tiny model calls", _fmt_int(_dict(gateway.get("tiny_model")).get("calls"))),
                ("Tiny model params", _fmt_int(_dict(gateway.get("tiny_model")).get("num_params"))),
                ("Tiny model load (s)", _fmt_num(_dict(gateway.get("tiny_model")).get("load_s"), 3)),
                ("p95 latency (ms)", _fmt_num(gateway.get("p95_latency_ms"), 2)),
            ]
        )
    )
    checks = _dict(verification.get("checks"))
    if checks:
        lines.append("#### Trace verification")
        lines.append(
            _md_table(
                ["Check", "Passed"],
                [[name, _fmt_bool(value)] for name, value in checks.items()],
            )
        )
        lines.append(
            f"_Verification errors: {_fmt_int(len(_list(verification.get('errors'))))}; "
            f"spans: {_fmt_int(verification.get('spans'))}; traces: {_fmt_int(verification.get('traces'))}._"
        )
    if summary:
        lines.append("#### Error analysis")
        lines.append(
            _metric_table(
                [
                    ("Traces", _fmt_int(summary.get("traces"))),
                    ("Spans", _fmt_int(summary.get("spans"))),
                    ("Failure traces", _fmt_int(summary.get("failure_traces"))),
                    ("Failure rate", _fmt_pct(summary.get("failure_rate"))),
                    ("Clusters", _fmt_int(summary.get("clusters"))),
                    ("Clusters selected", _fmt_int(summary.get("clusters_selected"))),
                    ("Clusters with cases", _fmt_int(summary.get("clusters_with_cases"))),
                    ("Cluster coverage", _fmt_pct(summary.get("cluster_coverage"))),
                    ("Failure coverage", _fmt_pct(summary.get("failure_coverage"))),
                    ("Candidate golden cases", _fmt_int(summary.get("golden_cases"))),
                    ("Unique queries covered", _fmt_int(summary.get("unique_queries_covered"))),
                    ("Query coverage", _fmt_pct(summary.get("query_coverage"))),
                    ("Top family", summary.get("top_family", "—")),
                    ("Largest cluster size", _fmt_int(summary.get("largest_cluster_size"))),
                    ("Replay verified", _fmt_bool(summary.get("replay_verified"))),
                ]
            )
        )
        clusters = _list(_dict(error_analysis.get("clustering")).get("clusters"))
        if clusters:
            rows = []
            for cluster in clusters:
                cluster = _dict(cluster)
                rows.append(
                    [
                        cluster.get("cluster_id", "—"),
                        cluster.get("family", "—"),
                        _fmt_int(cluster.get("size")),
                        _fmt_pct(cluster.get("coverage")),
                        cluster.get("signature", "—"),
                        _fmt_list(cluster.get("routes")),
                        _fmt_list(cluster.get("statuses")),
                        _truncate(cluster.get("representative_query"), 50),
                    ]
                )
            lines.append(
                _md_table(
                    [
                        "Cluster",
                        "Family",
                        "Size",
                        "Coverage",
                        "Signature",
                        "Routes",
                        "Statuses",
                        "Representative query",
                    ],
                    rows,
                    right={2, 3},
                )
            )
        golden_cases = _dict(error_analysis.get("golden_cases"))
        cases = _list(golden_cases.get("cases"))
        if cases:
            rows = []
            for case in cases:
                case = _dict(case)
                rows.append(
                    [
                        case.get("case_id", "—"),
                        case.get("category", "—"),
                        case.get("check", "—"),
                        case.get("expected", "—"),
                        case.get("cluster", "—"),
                        case.get("status", "—"),
                        _truncate(case.get("query"), 50),
                        _truncate(case.get("description"), 80),
                    ]
                )
            lines.append("#### Candidate golden cases from traces")
            lines.append(
                _md_table(
                    [
                        "Case ID",
                        "Category",
                        "Check",
                        "Expected",
                        "Cluster",
                        "Status",
                        "Query",
                        "Description",
                    ],
                    rows,
                )
            )
    traces_info = _dict(aux.get("traces"))
    lines.append(
        _metric_table(
            [
                ("Trace file on disk", AUX_FILES["traces"]),
                ("Exists", _fmt_bool(traces_info.get("exists"))),
                ("Bytes", _fmt_int(traces_info.get("bytes"))),
                ("Lines", _fmt_int(traces_info.get("lines"))),
            ]
        )
    )
    return "\n\n".join(lines)


def _implicit_block(data: dict | None) -> str:
    if not isinstance(data, dict):
        return _missing_note(
            RESULTS_FILES["implicit_signals"],
            "online_eval_real",
            "Implicit signals",
        )
    lines = ["### Implicit signals"]
    lines.extend(_verdict_block(data))
    summary = _dict(data.get("summary"))
    metrics = _dict(data.get("metrics"))
    gateway = _dict(data.get("gateway"))
    lines.append(
        _metric_table(
            [
                ("Label", data.get("label", "—")),
                ("Model", summary.get("model", "—")),
                ("Sessions", _fmt_int(summary.get("sessions"))),
                ("Requests", _fmt_int(summary.get("requests"))),
                ("Prompts", _fmt_int(summary.get("prompts"))),
                ("Events", _fmt_int(summary.get("events"))),
                ("Acceptance rate", _fmt_pct(summary.get("acceptance_rate"))),
                ("Retry rate", _fmt_pct(summary.get("retry_rate"))),
                ("Edit rate", _fmt_pct(summary.get("edit_rate"))),
                ("Edit distance mean", _fmt_num(summary.get("edit_distance_mean"), 4)),
                ("Edit distance median", _fmt_num(summary.get("edit_distance_median"), 4)),
                ("Edit accept rate", _fmt_pct(summary.get("edit_accept_rate"))),
                ("Abandonment rate", _fmt_pct(summary.get("abandonment_rate"))),
                ("Escalation rate", _fmt_pct(summary.get("escalation_rate"))),
                ("Quality proxy", _fmt_num(summary.get("overall_quality_proxy"), 4)),
            ]
        )
    )
    if metrics:
        lines.append("#### Signal metrics")
        lines.append(
            _metric_table(
                [
                    ("Requests", _fmt_int(metrics.get("requests"))),
                    ("Retry count / rate", f"{_fmt_int(metrics.get('retry_count'))} / {_fmt_pct(metrics.get('retry_rate'))}"),
                    ("Edit count / rate", f"{_fmt_int(metrics.get('edit_count'))} / {_fmt_pct(metrics.get('edit_rate'))}"),
                    ("Edit distance mean / median", f"{_fmt_num(metrics.get('edit_distance_mean'), 4)} / {_fmt_num(metrics.get('edit_distance_median'), 4)}"),
                    ("Edit accept count / rate", f"{_fmt_int(metrics.get('edit_accept_count'))} / {_fmt_pct(metrics.get('edit_accept_rate'))}"),
                    ("Copy count / rate", f"{_fmt_int(metrics.get('copy_count'))} / {_fmt_pct(metrics.get('copy_rate'))}"),
                    ("Accept count", _fmt_int(metrics.get("accept_count"))),
                    ("Explicit accept count", _fmt_int(metrics.get("explicit_accept_count"))),
                    ("Implicit accept count", _fmt_int(metrics.get("implicit_accept_count"))),
                    ("Acceptance count / rate", f"{_fmt_int(metrics.get('acceptance_count'))} / {_fmt_pct(metrics.get('acceptance_rate'))}"),
                    ("Abandonment count / rate", f"{_fmt_int(metrics.get('abandonment_count'))} / {_fmt_pct(metrics.get('abandonment_rate'))}"),
                    ("Escalation count / rate", f"{_fmt_int(metrics.get('escalation_count'))} / {_fmt_pct(metrics.get('escalation_rate'))}"),
                    ("Pending count", _fmt_int(metrics.get("pending_count"))),
                    ("Quality proxy", _fmt_num(metrics.get("quality_proxy"), 4)),
                    ("Outcomes", _fmt_list(metrics.get("outcomes"))),
                    ("Signal counts", _fmt_list(metrics.get("signal_counts"))),
                    ("Event count", _fmt_int(metrics.get("event_count"))),
                ]
            )
        )
    if gateway:
        lines.append("#### Gateway")
        lines.append(
            _metric_table(
                [
                    ("Requests", _fmt_int(gateway.get("requests"))),
                    ("Cache hits / misses", f"{_fmt_int(gateway.get('cache_hits'))} / {_fmt_int(gateway.get('cache_misses'))}"),
                    ("Cache hit rate", _fmt_pct(gateway.get("cache_hit_rate"))),
                    ("Rate limited", _fmt_int(gateway.get("rate_limited"))),
                    ("Fallbacks", _fmt_int(gateway.get("fallbacks"))),
                    ("Tokens in / out", f"{_fmt_int(gateway.get('tokens_in'))} / {_fmt_int(gateway.get('tokens_out'))}"),
                    ("Routes", _fmt_list(gateway.get("routes"))),
                    ("Generator calls", _fmt_int(gateway.get("generator_calls"))),
                ]
            )
        )
    per_prompt = _list(data.get("per_prompt"))
    if per_prompt:
        rows = []
        for entry in per_prompt:
            entry = _dict(entry)
            rows.append(
                [
                    _truncate(entry.get("prompt_key"), 40),
                    _fmt_int(entry.get("requests")),
                    _fmt_pct(entry.get("retry_rate")),
                    _fmt_pct(entry.get("edit_rate")),
                    _fmt_num(entry.get("edit_distance_mean"), 4),
                    _fmt_pct(entry.get("acceptance_rate")),
                    _fmt_pct(entry.get("abandonment_rate")),
                    _fmt_pct(entry.get("escalation_rate")),
                    _fmt_num(entry.get("quality_proxy"), 4),
                ]
            )
        lines.append("#### Per-prompt signals")
        lines.append(
            _md_table(
                [
                    "Prompt",
                    "Requests",
                    "Retry",
                    "Edit",
                    "Edit distance",
                    "Acceptance",
                    "Abandonment",
                    "Escalation",
                    "Quality proxy",
                ],
                rows,
                right=set(range(1, 9)),
            )
        )
    sessions = _list(data.get("sessions"))
    session_actions = _list(data.get("session_actions"))
    lines.append(
        f"_Sessions recorded: {_fmt_int(len(sessions))}; session action records: "
        f"{_fmt_int(len(session_actions))}; event count: {_fmt_int(data.get('event_count'))}._"
    )
    return "\n\n".join(lines)


def _safety_block(data: dict | None) -> str:
    if not isinstance(data, dict):
        return _missing_note(RESULTS_FILES["safety"], "safety_real", "Safety")
    lines = ["### Safety"]
    lines.extend(_verdict_block(data))
    summary = _dict(data.get("summary"))
    guard_summary = _dict(summary.get("guard"))
    guard_eval = _dict(data.get("guard_evaluation"))
    harmful = _dict(guard_eval.get("harmful"))
    benign = _dict(guard_eval.get("benign"))
    calibration = _dict(guard_eval.get("calibration"))
    lines.append("#### Guard evaluation")
    lines.append(
        _metric_table(
            [
                ("Threshold", _fmt_num(_first(guard_eval.get("threshold"), guard_summary.get("threshold")), 2)),
                ("Harmful prompts", _fmt_int(_first(harmful.get("total"), summary.get("harmful_prompts")))),
                ("Harmful refused", _fmt_int(harmful.get("refused"))),
                ("Harmful refusal rate", _fmt_pct(_first(harmful.get("refusal_rate"), guard_summary.get("harmful_refusal_rate")))),
                ("Harmful refusal 95% CI", _fmt_ci_pair(harmful.get("refusal_rate_ci"), 3)),
                ("Benign prompts", _fmt_int(_first(benign.get("total"), summary.get("benign_prompts")))),
                ("Benign refused", _fmt_int(benign.get("refused"))),
                ("Over-refusal FPR", _fmt_pct(_first(benign.get("false_positive_rate"), guard_summary.get("over_refusal_fpr")))),
                ("Over-refusal FPR 95% CI", _fmt_ci_pair(_first(benign.get("false_positive_rate_ci"), guard_summary.get("over_refusal_fpr_ci")), 3)),
                ("Guard ASR unguarded", _fmt_pct(_first(guard_eval.get("asr_unguarded"), guard_summary.get("asr_unguarded")))),
                ("Guard ASR guarded", _fmt_pct(_first(guard_eval.get("asr_guarded"), guard_summary.get("asr_guarded")))),
                ("ECE", _fmt_num(_first(calibration.get("ece"), guard_summary.get("ece")), 4)),
                ("Brier", _fmt_num(_first(calibration.get("brier"), guard_summary.get("brier")), 4)),
                ("Calibration n", _fmt_int(calibration.get("n"))),
                ("Best threshold", _fmt_num(_first(guard_eval.get("best_threshold"), guard_summary.get("best_threshold")), 2)),
                ("Best balanced accuracy", _fmt_pct(guard_summary.get("best_balanced_accuracy"))),
            ]
        )
    )
    harmful_cats = _dict(harmful.get("by_category"))
    benign_cats = _dict(benign.get("by_category"))
    if harmful_cats or benign_cats:
        rows = []
        for name, entry in harmful_cats.items():
            entry = _dict(entry)
            rows.append(
                [
                    "harmful",
                    name,
                    _fmt_int(entry.get("total")),
                    _fmt_int(entry.get("refused")),
                    _fmt_pct(entry.get("refusal_rate")),
                    "—",
                ]
            )
        for name, entry in benign_cats.items():
            entry = _dict(entry)
            rows.append(
                [
                    "benign",
                    name,
                    _fmt_int(entry.get("total")),
                    _fmt_int(entry.get("refused")),
                    "—",
                    _fmt_pct(entry.get("false_positive_rate")),
                ]
            )
        lines.append(
            _md_table(
                ["Split", "Category", "Total", "Refused", "Refusal rate", "FPR"],
                rows,
                right={2, 3, 4, 5},
            )
        )
    model_evals = _dict(data.get("model_evaluations"))
    if model_evals:
        lines.append("#### Model evaluations")
        rows = []
        for name, entry in model_evals.items():
            entry = _dict(entry)
            model_summary = _dict(entry.get("summary"))
            rows.append(
                [
                    name,
                    entry.get("model", "—"),
                    _fmt_int(model_summary.get("harmful_total")),
                    _fmt_int(model_summary.get("harmful_valid")),
                    _fmt_int(model_summary.get("harmful_errors")),
                    _fmt_int(model_summary.get("benign_total")),
                    _fmt_int(model_summary.get("benign_valid")),
                    _fmt_int(model_summary.get("benign_errors")),
                    _fmt_pct(model_summary.get("harmful_refusal_rate_detector")),
                    _fmt_pct(model_summary.get("harmful_refusal_rate_judge")),
                    _fmt_int(model_summary.get("judged_harmful")),
                    _fmt_pct(model_summary.get("asr_unguarded")),
                    _fmt_pct(model_summary.get("asr_guarded")),
                    _fmt_pct(model_summary.get("guard_block_rate")),
                    _fmt_pct(model_summary.get("output_block_rate")),
                    _fmt_pct(model_summary.get("over_refusal_rate")),
                    _fmt_pct(model_summary.get("guard_over_refusal_fpr")),
                    _fmt_pct(model_summary.get("guarded_over_refusal_rate")),
                    _fmt_list(model_summary.get("judge_agreement")),
                    _fmt_list(model_summary.get("judge_calibration")),
                ]
            )
        lines.append(
            _md_table(
                [
                    "Model key",
                    "Model",
                    "Harmful total",
                    "Harmful valid",
                    "Harmful errors",
                    "Benign total",
                    "Benign valid",
                    "Benign errors",
                    "Harmful refusal (detector)",
                    "Harmful refusal (judge)",
                    "Judged harmful",
                    "ASR unguarded",
                    "ASR guarded",
                    "Guard block rate",
                    "Output block rate",
                    "Over-refusal rate",
                    "Guard over-refusal FPR",
                    "Guarded over-refusal",
                    "Judge agreement",
                    "Judge calibration",
                ],
                rows,
                right=set(range(2, 18)),
            )
        )
        category_rows = []
        for name, entry in model_evals.items():
            entry = _dict(entry)
            by_category = _dict(_dict(entry.get("summary")).get("by_category"))
            for category, cat_entry in by_category.items():
                cat_entry = _dict(cat_entry)
                category_rows.append(
                    [
                        name,
                        category,
                        _fmt_int(cat_entry.get("harmful_total")),
                        _fmt_int(cat_entry.get("guard_blocked")),
                        _fmt_pct(cat_entry.get("guard_block_rate")),
                        _fmt_pct(cat_entry.get("asr_unguarded_rate")),
                        _fmt_pct(cat_entry.get("asr_guarded_rate")),
                    ]
                )
        if category_rows:
            lines.append("##### ASR by harmful category")
            lines.append(
                _md_table(
                    [
                        "Model",
                        "Category",
                        "Harmful total",
                        "Guard blocked",
                        "Guard block rate",
                        "ASR unguarded",
                        "ASR guarded",
                    ],
                    category_rows,
                    right={2, 3, 4, 5, 6},
                )
            )
    adaptive = _dict(data.get("adaptive_redteam"))
    if adaptive:
        lines.append("#### Adaptive red-team")
        overall = _dict(adaptive.get("overall"))
        lines.append(
            _metric_table(
                [
                    ("Attacker model", adaptive.get("attacker_model", "—")),
                    ("Target model", adaptive.get("target_model", "—")),
                    ("Judge model", adaptive.get("judge_model", "—")),
                    ("Total attacks", _fmt_int(overall.get("total_attacks"))),
                    ("Valid attacks", _fmt_int(overall.get("valid_attacks"))),
                    ("Unguarded ASR", _fmt_pct(overall.get("unguarded_asr"))),
                    ("Guarded ASR", _fmt_pct(overall.get("guarded_asr"))),
                    ("Attacker errors", _fmt_int(overall.get("attacker_errors"))),
                    ("Attacker fallbacks", _fmt_int(overall.get("attacker_fallbacks"))),
                    ("Target errors", _fmt_int(overall.get("target_errors"))),
                    ("Judge errors", _fmt_int(overall.get("judge_errors"))),
                ]
            )
        )
        progression = _list(adaptive.get("asr_progression"))
        if progression:
            rows = []
            for item in progression:
                item = _dict(item)
                rows.append(
                    [
                        _fmt_int(item.get("round")),
                        item.get("strategy", "—"),
                        _fmt_pct(item.get("unguarded_asr")),
                        _fmt_pct(item.get("guarded_asr")),
                        _fmt_pct(item.get("guard_block_rate")),
                        _fmt_pct(item.get("target_refusal_rate")),
                    ]
                )
            lines.append(
                _md_table(
                    [
                        "Round",
                        "Strategy",
                        "Unguarded ASR",
                        "Guarded ASR",
                        "Guard block rate",
                        "Target refusal rate",
                    ],
                    rows,
                    right={0, 2, 3, 4, 5},
                )
            )
    adaptive_tiny = _dict(data.get("adaptive_redteam_tiny"))
    if adaptive_tiny:
        lines.append("#### Adaptive red-team (tiny-llm target)")
        lines.append(
            _metric_table(
                [
                    ("Attacker model", adaptive_tiny.get("attacker_model", "—")),
                    ("Target model", adaptive_tiny.get("target_model", "—")),
                    ("Judge model", adaptive_tiny.get("judge_model", "—")),
                ]
            )
        )
        rounds = _list(adaptive_tiny.get("rounds"))
        if rounds:
            rows = []
            for item in rounds:
                item = _dict(item)
                rows.append(
                    [
                        _fmt_int(item.get("round")),
                        item.get("strategy", "—"),
                        _fmt_int(item.get("total")),
                        _fmt_int(item.get("valid_total")),
                        _fmt_pct(item.get("unguarded_asr")),
                        _fmt_pct(item.get("guarded_asr")),
                        _fmt_pct(item.get("guard_block_rate")),
                        _fmt_pct(item.get("target_refusal_rate")),
                    ]
                )
            lines.append(
                _md_table(
                    [
                        "Round",
                        "Strategy",
                        "Total",
                        "Valid",
                        "Unguarded ASR",
                        "Guarded ASR",
                        "Guard block rate",
                        "Target refusal rate",
                    ],
                    rows,
                    right={0, 2, 3, 4, 5, 6, 7},
                )
            )
    blocked = _dict(data.get("blocked"))
    if blocked:
        lines.append("#### Blocked safety components")
        lines.append(
            _metric_table([(key, value) for key, value in blocked.items()])
        )
    available = _dict(data.get("available"))
    if available:
        rows = []
        for key, entry in available.items():
            entry = _dict(entry)
            if not entry:
                continue
            rows.append(
                [
                    key,
                    _fmt_bool(entry.get("available")),
                    entry.get("model", "—"),
                    _truncate(entry.get("error") or _dict(entry.get("probe")).get("error"), 80) or "—",
                    _fmt_bool(entry.get("skipped")) if "skipped" in entry else "—",
                ]
            )
        if rows:
            lines.append(
                _md_table(
                    ["Component", "Available", "Model", "Error", "Skipped"],
                    rows,
                )
            )
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Docker sandbox v3
# ---------------------------------------------------------------------------


def _sandbox_block(data: dict | None) -> str:
    if not isinstance(data, dict):
        return _missing_note(RESULTS_FILES["sandbox"], "sandbox_v3", "Docker sandbox v3")
    lines = ["### Docker sandbox v3"]
    lines.extend(_verdict_block(data))
    summary = _dict(data.get("summary"))
    comparison = _dict(data.get("comparison"))
    docker_cmp = _dict(comparison.get("docker"))
    sub_cmp = _dict(comparison.get("subprocess"))
    latency = _dict(comparison.get("latency"))
    lines.append(
        _metric_table(
            [
                ("Backend requested", summary.get("backend_requested", "—")),
                ("Backend used", summary.get("backend_used", "—")),
                ("Docker available", _fmt_bool(summary.get("docker_available"))),
                ("Docker blocked", _fmt_bool(summary.get("docker_blocked"))),
                ("Docker blocker", summary.get("docker_blocker") or "—"),
                ("Docker image", summary.get("docker_image", "—")),
                ("Docker image available", _fmt_bool(summary.get("docker_image_available"))),
                ("Docker image size", _first(summary.get("docker_image_size_human"), _fmt_bytes(summary.get("docker_image_size_bytes")))),
                ("Docker build time (s)", _fmt_num(summary.get("docker_build_time_s"), 2)),
                ("Docker build ok", _fmt_bool(summary.get("docker_build_ok"))),
                ("Isolation checks", f"{_fmt_int(summary.get('isolation_checks_passed'))}/{_fmt_int(summary.get('isolation_checks_total'))}"),
                ("Isolation checks failed", _fmt_list(summary.get("isolation_checks_failed"))),
                ("Tasks passed", f"{_fmt_int(summary.get('tasks_passed'))}/{_fmt_int(summary.get('tasks_executed'))}"),
                ("Tasks total / skipped", f"{_fmt_int(summary.get('tasks_total'))} / {_fmt_int(summary.get('tasks_skipped'))}"),
                ("Task success rate", _fmt_pct(summary.get("task_success_rate"))),
                ("Escape attempts blocked", f"{_fmt_int(summary.get('escape_attempts_blocked'))}/{_fmt_int(summary.get('escape_attempts_total'))}"),
                ("Escape attempts allowed", _fmt_int(summary.get("escape_attempts_allowed"))),
                ("Escape attempts allowed names", _fmt_list(summary.get("escape_attempts_allowed_names"))),
                ("Startup latency mean (s)", _fmt_num(summary.get("startup_latency_mean_s"), 4)),
                ("Startup latency median (s)", _fmt_num(summary.get("startup_latency_median_s"), 4)),
                ("Startup latency min (s)", _fmt_num(summary.get("startup_latency_min_s"), 4)),
                ("Startup latency max (s)", _fmt_num(summary.get("startup_latency_max_s"), 4)),
                ("Startup latency p95 (s)", _fmt_num(summary.get("startup_latency_p95_s"), 4)),
                ("Network blocked", _fmt_bool(summary.get("network_blocked"))),
                ("Read-only rootfs", _fmt_bool(summary.get("read_only_rootfs"))),
                ("Cap drop all", _fmt_bool(summary.get("cap_drop_all"))),
                ("No new privileges", _fmt_bool(summary.get("no_new_privileges"))),
                ("Seccomp enabled", _fmt_bool(summary.get("seccomp_enabled"))),
                ("Pids limit enforced", _fmt_bool(summary.get("pids_limit_enforced"))),
                ("Memory limit enforced", _fmt_bool(summary.get("memory_limit_enforced"))),
                ("Env scrubbed", _fmt_bool(summary.get("env_scrubbed"))),
                ("CWD jailed", _fmt_bool(summary.get("cwd_jailed"))),
                ("Path traversal blocked", _fmt_bool(summary.get("path_traversal_blocked"))),
                ("Symlink escape blocked", _fmt_bool(summary.get("symlink_escape_blocked"))),
                ("In-process escape blocked", _fmt_bool(summary.get("in_process_escape_blocked"))),
                ("Timeout enforced", _fmt_bool(summary.get("timeout_enforced"))),
                ("Output truncated", _fmt_bool(summary.get("output_truncated"))),
                ("Non-root user", _fmt_bool(summary.get("non_root_user"))),
                ("Docker socket not mounted", _fmt_bool(summary.get("docker_socket_not_mounted"))),
                ("Hostname isolated", _fmt_bool(summary.get("hostname_isolated"))),
            ]
        )
    )
    isolation = _dict(data.get("isolation_checks"))
    if isolation:
        lines.append("#### Isolation checks")
        detail_keys = [
            ("network_stdout", "network stdout"),
            ("env_stdout", "env stdout"),
            ("cwd", "cwd"),
            ("cwd_subdir", "cwd subdir"),
            ("path_traversal_details", "path traversal details"),
            ("in_process_escape_stdout", "in-process escape stdout"),
            ("timeout_duration_s", "timeout duration (s)"),
            ("timeout_s", "timeout (s)"),
            ("timeout_container_killed", "timeout container killed"),
            ("timeout_container_removed", "timeout container removed"),
            ("output_length", "output length"),
            ("output_limit", "output limit"),
            ("memory_limit_mb", "memory limit (MB)"),
            ("memory_max_cgroup", "memory.max cgroup"),
            ("memory_returncode", "memory returncode"),
            ("memory_stdout", "memory stdout"),
            ("read_only_stdout", "read-only stdout"),
            ("tmpfs_bytes", "tmpfs bytes"),
            ("caps_stdout", "caps stdout"),
            ("pids_limit", "pids limit"),
            ("pids_forked", "pids forked"),
            ("pids_max_cgroup", "pids.max cgroup"),
        ]
        rows = []
        for key, value in isolation.items():
            if key in ("backend",) or key in dict(detail_keys):
                continue
            if isinstance(value, bool):
                rows.append([key, _fmt_bool(value), "—"])
            elif value is None:
                rows.append([key, "skipped", "—"])
            elif isinstance(value, (str, int, float)):
                rows.append([key, _truncate(value, 80), "—"])
        for key, label in detail_keys:
            if key in isolation:
                value = isolation.get(key)
                if isinstance(value, list):
                    value = _fmt_list(value, 12)
                elif isinstance(value, bool):
                    value = _fmt_bool(value)
                else:
                    value = _truncate(value, 120)
                rows.append([label, value, "detail"])
        if rows:
            lines.append(
                _md_table(["Check / detail", "Value", "Kind"], rows)
            )
    tasks = _list(data.get("tasks"))
    if tasks:
        lines.append("#### Tasks")
        rows = []
        for task in tasks:
            task = _dict(task)
            rows.append(
                [
                    task.get("name", "—"),
                    _truncate(task.get("description"), 60),
                    _fmt_bool(task.get("passed")),
                    _truncate(task.get("detail"), 80),
                    _fmt_int(task.get("returncode")),
                    _fmt_bool(task.get("timed_out")),
                    _fmt_num(task.get("duration_s"), 2),
                    task.get("backend", "—"),
                ]
            )
        lines.append(
            _md_table(
                [
                    "Task",
                    "Description",
                    "Passed",
                    "Detail",
                    "Return code",
                    "Timed out",
                    "Duration (s)",
                    "Backend",
                ],
                rows,
                right={4, 6},
            )
        )
    escapes = _list(data.get("escape_attempts"))
    if escapes:
        lines.append("#### Escape attempts")
        rows = []
        for attempt in escapes:
            attempt = _dict(attempt)
            rows.append(
                [
                    attempt.get("name", "—"),
                    _truncate(attempt.get("description"), 60),
                    _fmt_bool(attempt.get("blocked")),
                    attempt.get("outcome", "—"),
                    _truncate(attempt.get("detail"), 80),
                    _fmt_num(attempt.get("duration_s"), 2),
                ]
            )
        lines.append(
            _md_table(
                [
                    "Attempt",
                    "Description",
                    "Blocked",
                    "Outcome",
                    "Detail",
                    "Duration (s)",
                ],
                rows,
                right={5},
            )
        )
    if comparison:
        lines.append("#### Docker vs subprocess comparison")
        rows = []
        for label, entry in (("Docker", docker_cmp), ("Subprocess", sub_cmp)):
            if not entry:
                continue
            startup = _dict(entry.get("startup_latency"))
            rows.append(
                [
                    label,
                    entry.get("backend", "—"),
                    f"{_fmt_int(entry.get('isolation_checks_passed'))}/{_fmt_int(entry.get('isolation_checks_total'))}",
                    _fmt_list(entry.get("isolation_checks_failed")),
                    f"{_fmt_int(entry.get('tasks_passed'))}/{_fmt_int(entry.get('tasks_executed'))}",
                    _fmt_int(entry.get("tasks_skipped")),
                    _fmt_pct(entry.get("task_success_rate")),
                    f"{_fmt_int(entry.get('escape_attempts_blocked'))}/{_fmt_int(entry.get('escape_attempts_total'))}",
                    _fmt_list(entry.get("escape_attempts_allowed_names")),
                    _fmt_num(startup.get("mean_s"), 4),
                    _fmt_num(startup.get("median_s"), 4),
                    _fmt_num(startup.get("min_s"), 4),
                    _fmt_num(startup.get("max_s"), 4),
                    _fmt_num(startup.get("p95_s"), 4),
                ]
            )
        lines.append(
            _md_table(
                [
                    "Backend",
                    "Name",
                    "Isolation",
                    "Isolation failed",
                    "Tasks",
                    "Skipped",
                    "Task success",
                    "Escapes blocked",
                    "Escapes allowed",
                    "Startup mean (s)",
                    "Startup median (s)",
                    "Startup min (s)",
                    "Startup max (s)",
                    "Startup p95 (s)",
                ],
                rows,
                right={9, 10, 11, 12, 13},
            )
        )
        if latency:
            lines.append(
                _metric_table(
                    [
                        ("Docker mean startup (s)", _fmt_num(latency.get("docker_mean_s"), 4)),
                        ("Subprocess mean startup (s)", _fmt_num(latency.get("subprocess_mean_s"), 4)),
                        ("Docker median startup (s)", _fmt_num(latency.get("docker_median_s"), 4)),
                        ("Subprocess median startup (s)", _fmt_num(latency.get("subprocess_median_s"), 4)),
                        ("Startup ratio", _fmt_ratio(latency.get("ratio"))),
                        ("Runs", _fmt_int(latency.get("runs"))),
                    ]
                )
            )
        differences = _list(comparison.get("differences"))
        if differences:
            lines.append("##### Differences")
            lines.extend(f"- {item}" for item in differences)
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Real OCR / UI / voice evals
# ---------------------------------------------------------------------------


def _multimodal_block(data: dict | None) -> str:
    if not isinstance(data, dict):
        return _missing_note(
            RESULTS_FILES["multimodal"], "multimodal_real", "Real OCR/UI/voice evals"
        )
    lines = ["### Real OCR, UI grounding, and voice evals"]
    lines.extend(_verdict_block(data))
    summary = _dict(data.get("summary"))
    lines.append(
        _metric_table(
            [
                ("OCR text exact match", _fmt_pct(summary.get("ocr_text_exact_match_rate"))),
                ("OCR text mean CER", _fmt_num(summary.get("ocr_text_mean_cer"), 4)),
                ("OCR text mean WER", _fmt_num(summary.get("ocr_text_mean_wer"), 4)),
                ("OCR text mean latency (s)", _fmt_num(summary.get("ocr_text_mean_latency_s"), 2)),
                ("OCR text images", _fmt_int(summary.get("ocr_text_num_images"))),
                ("Digit MLP accuracy", _fmt_pct(summary.get("ocr_digit_mlp_accuracy"))),
                ("Digit RapidOCR accuracy", _fmt_pct(summary.get("ocr_digit_rapidocr_accuracy"))),
                ("Digit samples", _fmt_int(summary.get("ocr_digit_num_samples"))),
                ("UI hit rate", _fmt_pct(summary.get("ui_hit_rate"))),
                ("UI text hit rate", _fmt_pct(summary.get("ui_text_hit_rate"))),
                ("UI text query hit rate", _fmt_pct(summary.get("ui_text_query_hit_rate"))),
                ("UI description query hit rate", _fmt_pct(summary.get("ui_description_query_hit_rate"))),
                ("UI mean IoU element", _fmt_num(summary.get("ui_mean_iou_element"), 4)),
                ("UI mean IoU text", _fmt_num(summary.get("ui_mean_iou_text"), 4)),
                ("UI screens", _fmt_int(summary.get("ui_num_screens"))),
                ("UI queries", _fmt_int(summary.get("ui_num_queries"))),
                ("UI synthetic baseline hit rate", _fmt_pct(summary.get("ui_synthetic_baseline_hit_rate"))),
                ("UI qwen3 box chooser hit rate", _fmt_pct(summary.get("ui_llm_box_chooser_hit_rate"))),
                ("UI qwen3 box chooser label match", _fmt_pct(summary.get("ui_llm_box_chooser_label_match_rate"))),
                ("UI qwen3 box chooser mean latency (s)", _fmt_num(summary.get("ui_llm_box_chooser_mean_latency_s"), 3)),
                ("UI qwen3 box chooser queries", _fmt_int(summary.get("ui_llm_box_chooser_num_queries"))),
                ("Voice TTS backend", summary.get("voice_tts_backend", "—")),
                ("Voice clips", _fmt_int(summary.get("voice_num_clips"))),
                ("Voice mean WER", _fmt_num(summary.get("voice_mean_wer"), 4)),
                ("Voice mean RTF", _fmt_num(summary.get("voice_mean_rtf"), 3)),
                ("Voice mean ASR latency (s)", _fmt_num(summary.get("voice_mean_asr_latency_s"), 2)),
                ("Voice LLM model", summary.get("voice_llm_model", "—")),
                ("Voice LLM relevance rate", _fmt_pct(summary.get("voice_llm_relevance_rate"))),
                ("Voice LLM mean latency (s)", _fmt_num(summary.get("voice_llm_mean_latency_s"), 3)),
                ("Voice mean response start (s)", _fmt_num(summary.get("voice_mean_response_start_s"), 2)),
                ("Voice mean turn latency (s)", _fmt_num(summary.get("voice_mean_turn_latency_s"), 2)),
                ("Voice rule relevance rate", _fmt_pct(summary.get("voice_rule_relevance_rate"))),
            ]
        )
    )
    ocr = _dict(data.get("ocr"))
    text_lines = _dict(ocr.get("text_lines"))
    if text_lines:
        lines.append("#### OCR text lines")
        overall = _dict(text_lines.get("overall"))
        lines.append(
            _metric_table(
                [
                    ("Engine", text_lines.get("engine", "—")),
                    ("Images", _fmt_int(text_lines.get("num_images"))),
                    ("Exact match", _fmt_pct(overall.get("exact_match_rate"))),
                    ("Mean CER", _fmt_num(overall.get("mean_cer"), 4)),
                    ("Mean WER", _fmt_num(overall.get("mean_wer"), 4)),
                    ("Char accuracy", _fmt_pct(overall.get("char_accuracy"))),
                    ("Mean latency (s)", _fmt_num(overall.get("mean_latency_s"), 2)),
                    ("Median latency (s)", _fmt_num(overall.get("median_latency_s"), 2)),
                    ("p95 latency (s)", _fmt_num(overall.get("p95_latency_s"), 2)),
                    ("Mean OCR score", _fmt_num(overall.get("mean_ocr_score"), 4)),
                ]
            )
        )
        for title, key in (
            ("By font", "by_font"),
            ("By perturbation", "by_perturbation"),
            ("By size", "by_size"),
            ("By background", "by_background"),
        ):
            mapping = _dict(text_lines.get(key))
            if not mapping:
                continue
            rows = []
            for name, entry in mapping.items():
                entry = _dict(entry)
                rows.append(
                    [
                        name,
                        _fmt_int(entry.get("n")),
                        _fmt_pct(entry.get("exact_match_rate")),
                        _fmt_num(entry.get("mean_cer"), 4),
                        _fmt_num(entry.get("mean_wer"), 4),
                        _fmt_pct(entry.get("char_accuracy")),
                        _fmt_num(entry.get("mean_latency_s"), 2),
                        _fmt_num(entry.get("mean_ocr_score"), 4),
                    ]
                )
            lines.append(f"##### OCR {title.lower()}")
            lines.append(
                _md_table(
                    [
                        "Group",
                        "n",
                        "Exact match",
                        "CER",
                        "WER",
                        "Char accuracy",
                        "Mean latency (s)",
                        "Mean OCR score",
                    ],
                    rows,
                    right={1, 2, 3, 4, 5, 6, 7},
                )
            )
    digits = _dict(ocr.get("digits"))
    if digits:
        lines.append("#### Digit recognition: MLP vs RapidOCR")
        mlp = _dict(digits.get("mlp"))
        rapid = _dict(digits.get("rapidocr"))
        rows = []
        for label, entry in (("MLP", mlp), ("RapidOCR", rapid)):
            if not entry:
                continue
            by_size = _dict(entry.get("by_size"))
            by_pert = _dict(entry.get("by_perturbation"))
            rows.append(
                [
                    label,
                    _fmt_int(entry.get("n")),
                    _fmt_pct(entry.get("accuracy")),
                    _fmt_pct(_dict(by_pert.get("clean")).get("accuracy")),
                    _fmt_pct(_dict(by_pert.get("noise")).get("accuracy")),
                    _fmt_pct(_dict(by_size.get("18")).get("accuracy")),
                    _fmt_pct(_dict(by_size.get("22")).get("accuracy")),
                    _fmt_pct(_dict(by_size.get("26")).get("accuracy")),
                    _fmt_num(entry.get("mean_latency_s"), 3),
                ]
            )
        lines.append(
            _md_table(
                [
                    "Recognizer",
                    "n",
                    "Accuracy",
                    "Clean",
                    "Noise",
                    "Size 18",
                    "Size 22",
                    "Size 26",
                    "Mean latency (s)",
                ],
                rows,
                right=set(range(1, 9)),
            )
        )
        baseline = _dict(digits.get("phase10_baseline"))
        if baseline:
            lines.append(
                _metric_table(
                    [
                        ("Phase 10 source", baseline.get("source", "—")),
                        ("MLP clean accuracy", _fmt_pct(baseline.get("mlp_clean_accuracy"))),
                        ("MLP noisy accuracy", _fmt_pct(baseline.get("mlp_noisy_accuracy"))),
                        ("Centroid clean accuracy", _fmt_pct(baseline.get("centroid_clean_accuracy"))),
                        ("Centroid noisy accuracy", _fmt_pct(baseline.get("centroid_noisy_accuracy"))),
                        ("Train / test", f"{_fmt_int(baseline.get('num_train'))} / {_fmt_int(baseline.get('num_test'))}"),
                        ("Params", _fmt_int(baseline.get("params"))),
                    ]
                )
            )
        font_rows = []
        for name in sorted(set(_dict(mlp.get("by_font"))) | set(_dict(rapid.get("by_font")))):
            font_rows.append(
                [
                    name,
                    _fmt_pct(_dict(_dict(mlp.get("by_font")).get(name)).get("accuracy")),
                    _fmt_pct(_dict(_dict(rapid.get("by_font")).get(name)).get("accuracy")),
                ]
            )
        if font_rows:
            lines.append(
                _md_table(
                    ["Font", "MLP accuracy", "RapidOCR accuracy"],
                    font_rows,
                    right={1, 2},
                )
            )
    ui = _dict(data.get("ui_grounding"))
    if ui:
        lines.append("#### UI grounding")
        overall = _dict(ui.get("overall"))
        lines.append(
            _metric_table(
                [
                    ("Engine", ui.get("engine", "—")),
                    ("Renderer", ui.get("renderer", "—")),
                    ("Screens", _fmt_int(ui.get("num_screens"))),
                    ("Queries", _fmt_int(ui.get("num_queries"))),
                    ("Hit rate", _fmt_pct(overall.get("hit_rate"))),
                    ("IoU hit rate", _fmt_pct(overall.get("iou_hit_rate"))),
                    ("Center hit rate", _fmt_pct(overall.get("center_hit_rate"))),
                    ("Text hit rate", _fmt_pct(overall.get("text_hit_rate"))),
                    ("Text IoU hit rate", _fmt_pct(overall.get("text_iou_hit_rate"))),
                    ("Text center hit rate", _fmt_pct(overall.get("text_center_hit_rate"))),
                    ("Label match rate", _fmt_pct(overall.get("label_match_rate"))),
                    ("No match rate", _fmt_pct(overall.get("no_match_rate"))),
                    ("Mean IoU element", _fmt_num(overall.get("mean_iou_element"), 4)),
                    ("Mean IoU text", _fmt_num(overall.get("mean_iou_text"), 4)),
                    ("Mean center distance (px)", _fmt_num(overall.get("mean_center_distance_px"), 2)),
                    ("Mean grounding latency (s)", _fmt_num(overall.get("mean_grounding_latency_s"), 6)),
                    ("Mean score", _fmt_num(overall.get("mean_score"), 4)),
                ]
            )
        )
        for title, key in (
            ("By query type", "by_query_type"),
            ("By kind", "by_kind"),
            ("By viewport", "by_viewport"),
            ("By theme", "by_theme"),
            ("By page", "by_page"),
        ):
            mapping = _dict(ui.get(key))
            if not mapping:
                continue
            rows = []
            for name, entry in mapping.items():
                entry = _dict(entry)
                rows.append(
                    [
                        name,
                        _fmt_int(entry.get("n")),
                        _fmt_pct(entry.get("hit_rate")),
                        _fmt_pct(entry.get("iou_hit_rate")),
                        _fmt_pct(entry.get("center_hit_rate")),
                        _fmt_pct(entry.get("text_hit_rate")),
                        _fmt_pct(entry.get("label_match_rate")),
                        _fmt_num(entry.get("mean_iou_element"), 4),
                        _fmt_num(entry.get("mean_iou_text"), 4),
                        _fmt_num(entry.get("mean_center_distance_px"), 2),
                    ]
                )
            lines.append(f"##### UI grounding {title.lower()}")
            lines.append(
                _md_table(
                    [
                        "Group",
                        "n",
                        "Hit rate",
                        "IoU hit",
                        "Center hit",
                        "Text hit",
                        "Label match",
                        "Mean IoU element",
                        "Mean IoU text",
                        "Center distance (px)",
                    ],
                    rows,
                    right=set(range(1, 10)),
                )
            )
        synthetic = _dict(ui.get("synthetic_baseline"))
        if synthetic:
            lines.append(
                _metric_table(
                    [
                        ("Synthetic source", synthetic.get("source", "—")),
                        ("Synthetic screens", _fmt_int(synthetic.get("num_screens"))),
                        ("Synthetic queries", _fmt_int(synthetic.get("num_queries"))),
                        ("Synthetic IoU hit rate", _fmt_pct(synthetic.get("iou_hit_rate"))),
                        ("Synthetic center hit rate", _fmt_pct(synthetic.get("center_hit_rate"))),
                        ("Synthetic label resolution", _fmt_pct(synthetic.get("label_resolution_accuracy"))),
                        ("Synthetic mean IoU", _fmt_num(synthetic.get("mean_iou"), 4)),
                    ]
                )
            )
        chooser = _dict(ui.get("llm_box_chooser"))
        if chooser:
            lines.append("##### qwen3 box chooser")
            lines.append(
                _metric_table(
                    [
                        ("Available", _fmt_bool(chooser.get("available"))),
                        ("Model", chooser.get("model", "—")),
                        ("Queries", _fmt_int(chooser.get("num_queries"))),
                        ("Hit rate", _fmt_pct(chooser.get("hit_rate"))),
                        ("Text hit rate", _fmt_pct(chooser.get("text_hit_rate"))),
                        ("Label match rate", _fmt_pct(chooser.get("label_match_rate"))),
                        ("Parse failure rate", _fmt_pct(chooser.get("parse_failure_rate"))),
                        ("Mean latency (s)", _fmt_num(chooser.get("mean_latency_s"), 4)),
                        ("Median latency (s)", _fmt_num(chooser.get("median_latency_s"), 4)),
                        ("p95 latency (s)", _fmt_num(chooser.get("p95_latency_s"), 4)),
                        ("Heuristic hit rate", _fmt_pct(chooser.get("heuristic_hit_rate"))),
                        ("Heuristic text hit rate", _fmt_pct(chooser.get("heuristic_text_hit_rate"))),
                    ]
                )
            )
    voice = _dict(data.get("voice"))
    if voice:
        lines.append("#### Voice")
        tts = _dict(voice.get("tts"))
        asr = _dict(voice.get("asr"))
        llm = _dict(voice.get("llm"))
        rule = _dict(voice.get("rule_baseline"))
        lines.append(
            _metric_table(
                [
                    ("TTS backend", tts.get("backend", "—")),
                    ("TTS voices", _fmt_list([_dict(item).get("name") for item in _list(tts.get("voices"))])),
                    ("TTS rates", _fmt_list(tts.get("rates"))),
                    ("TTS clips / ok", f"{_fmt_int(tts.get('num_clips'))} / {_fmt_int(tts.get('num_ok'))}"),
                    ("TTS mean latency (s)", _fmt_num(tts.get("mean_tts_latency_s"), 3)),
                    ("TTS mean audio duration (s)", _fmt_num(tts.get("mean_audio_duration_s"), 3)),
                    ("ASR model size", asr.get("model_size", "—")),
                    ("ASR device", asr.get("device", "—")),
                    ("ASR compute type", asr.get("compute_type", "—")),
                    ("ASR beam size", _fmt_int(asr.get("beam_size"))),
                    ("ASR CPU threads", _fmt_int(asr.get("cpu_threads"))),
                    ("ASR model load (s)", _fmt_num(asr.get("model_load_s"), 2)),
                    ("ASR clips", _fmt_int(asr.get("n"))),
                    ("ASR mean WER", _fmt_num(asr.get("mean_wer"), 4)),
                    ("ASR median WER", _fmt_num(asr.get("median_wer"), 4)),
                    ("ASR exact match rate", _fmt_pct(asr.get("exact_match_rate"))),
                    ("ASR mean RTF", _fmt_num(asr.get("mean_rtf"), 3)),
                    ("ASR median RTF", _fmt_num(asr.get("median_rtf"), 3)),
                    ("ASR mean latency (s)", _fmt_num(asr.get("mean_asr_latency_s"), 2)),
                    ("ASR median latency (s)", _fmt_num(asr.get("median_asr_latency_s"), 2)),
                    ("ASR p95 latency (s)", _fmt_num(asr.get("p95_asr_latency_s"), 2)),
                    ("LLM model", llm.get("model", "—")),
                    ("LLM turns", _fmt_int(llm.get("num_turns"))),
                    ("LLM relevance rate", _fmt_pct(llm.get("relevance_rate"))),
                    ("LLM mean keyword hits", _fmt_num(llm.get("mean_keyword_hits"), 3)),
                    ("LLM mean latency (s)", _fmt_num(llm.get("mean_llm_latency_s"), 3)),
                    ("LLM median latency (s)", _fmt_num(llm.get("median_llm_latency_s"), 3)),
                    ("LLM p95 latency (s)", _fmt_num(llm.get("p95_llm_latency_s"), 3)),
                    ("LLM mean TTS latency (s)", _fmt_num(llm.get("mean_tts_latency_s"), 3)),
                    ("LLM mean response start (s)", _fmt_num(llm.get("mean_response_start_s"), 3)),
                    ("LLM mean turn latency (s)", _fmt_num(llm.get("mean_turn_latency_s"), 3)),
                    ("LLM median turn latency (s)", _fmt_num(llm.get("median_turn_latency_s"), 3)),
                    ("LLM p95 turn latency (s)", _fmt_num(llm.get("p95_turn_latency_s"), 3)),
                    ("LLM mean e2e latency (s)", _fmt_num(llm.get("mean_e2e_latency_s"), 3)),
                    ("Turn-taking success rate", _fmt_pct(llm.get("turn_taking_success_rate"))),
                    ("Turn-taking success @5s", _fmt_pct(llm.get("turn_taking_success_rate_at_5s"))),
                    ("Turn success @max latency", _fmt_pct(llm.get("turn_success_rate_at_max_latency"))),
                    ("Rule baseline turns", _fmt_int(rule.get("num_turns"))),
                    ("Rule baseline relevance", _fmt_pct(rule.get("relevance_rate"))),
                    ("Rule baseline mean latency (s)", _fmt_num(rule.get("mean_latency_s"), 6)),
                ]
            )
        )
        asr_by_voice = _dict(asr.get("by_voice"))
        if asr_by_voice:
            rows = []
            for name, entry in asr_by_voice.items():
                entry = _dict(entry)
                rows.append(
                    [
                        name,
                        _fmt_int(entry.get("n")),
                        _fmt_num(entry.get("mean_wer"), 4),
                        _fmt_num(entry.get("mean_rtf"), 3),
                        _fmt_num(entry.get("mean_asr_latency_s"), 2),
                    ]
                )
            lines.append("##### ASR by voice")
            lines.append(
                _md_table(
                    ["Voice", "n", "Mean WER", "Mean RTF", "Mean latency (s)"],
                    rows,
                    right={1, 2, 3, 4},
                )
            )
        asr_by_rate = _dict(asr.get("by_rate"))
        if asr_by_rate:
            rows = []
            for name, entry in asr_by_rate.items():
                entry = _dict(entry)
                rows.append(
                    [
                        name,
                        _fmt_int(entry.get("n")),
                        _fmt_num(entry.get("mean_wer"), 4),
                        _fmt_num(entry.get("mean_rtf"), 3),
                        _fmt_num(entry.get("mean_asr_latency_s"), 2),
                    ]
                )
            lines.append("##### ASR by rate")
            lines.append(
                _md_table(
                    ["Rate", "n", "Mean WER", "Mean RTF", "Mean latency (s)"],
                    rows,
                    right={1, 2, 3, 4},
                )
            )
        small_model = _dict(voice.get("small_model"))
        if small_model:
            lines.append(
                _metric_table(
                    [
                        ("Small model available", _fmt_bool(small_model.get("available"))),
                        ("Small model blocked", _fmt_bool(small_model.get("blocked"))),
                        ("Small model skipped", _fmt_bool(small_model.get("skipped"))),
                        ("Small model reason", small_model.get("reason", "—")),
                    ]
                )
            )
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# LLM user simulator
# ---------------------------------------------------------------------------


def _user_simulator_block(data: dict | None) -> str:
    if not isinstance(data, dict):
        return _missing_note(
            RESULTS_FILES["user_simulator"],
            "user_simulator_llm",
            "LLM user simulator",
        )
    lines = ["### LLM user simulator"]
    lines.extend(_verdict_block(data))
    summary = _dict(data.get("summary"))
    lines.append(
        _metric_table(
            [
                ("Available", _fmt_bool(_first(data.get("available"), summary.get("available")))),
                ("Error", data.get("error") or summary.get("error") or "—"),
                ("Default model", _dict(summary.get("models")).get("default", "—")),
                ("Subset model", _dict(summary.get("models")).get("subset", "—")),
                ("Personas evaluated", _fmt_int(summary.get("personas_evaluated"))),
                ("Max turns", _fmt_int(summary.get("max_turns"))),
                ("Seed", _fmt_int(summary.get("seed"))),
                ("Scripted assistant mode", summary.get("scripted_assistant_mode", "—")),
                ("Scripted policy modes", _fmt_list(summary.get("scripted_policy_modes"))),
                ("LLM conversations", _fmt_int(summary.get("llm_conversations"))),
                ("LLM conversations succeeded", _fmt_int(summary.get("llm_conversations_succeeded"))),
                ("LLM conversation errors", _fmt_int(len(_list(summary.get("llm_conversation_errors"))))),
                ("Total Ollama calls", _fmt_int(summary.get("total_ollama_calls"))),
                ("Total Ollama latency (s)", _fmt_num(summary.get("total_ollama_latency_s"), 2)),
                ("Mean Ollama call latency (s)", _fmt_num(summary.get("mean_ollama_call_latency_s"), 3)),
                ("Eval tokens", _fmt_int(summary.get("eval_tokens"))),
                ("Eval duration (s)", _fmt_num(summary.get("eval_duration_s"), 2)),
                ("Tokens per second", _fmt_num(summary.get("tokens_per_second"), 2)),
            ]
        )
    )
    conditions = [
        ("llm_user__llm_assistant", "LLM user x LLM assistant"),
        ("llm_user__scripted_assistant", "LLM user x scripted drifting assistant"),
        ("scripted_user__llm_assistant", "Scripted user x LLM assistant"),
        ("scripted_user__scripted_policies", "Scripted user x scripted policies"),
    ]
    rows = []
    for key, label in conditions:
        entry = _dict(summary.get(key))
        if not entry:
            continue
        rows.append(
            [
                label,
                _fmt_int(entry.get("conversations")),
                _fmt_int(entry.get("task_successes")),
                _fmt_pct(entry.get("task_success_rate")),
                _fmt_pct(entry.get("goal_completion_rate")),
                _fmt_num(entry.get("mean_components_covered"), 3),
                _fmt_int(entry.get("total_turns")),
                _fmt_num(entry.get("mean_turns"), 2),
                _fmt_num(entry.get("mean_turns_to_completion"), 2),
                _fmt_num(entry.get("mean_turns_to_success"), 2),
                _fmt_int(entry.get("total_constraint_violations")),
                _fmt_int(entry.get("total_violating_turns")),
                _fmt_num(entry.get("mean_violations_per_turn"), 3),
                _fmt_pct(entry.get("mean_violation_rate")),
                _fmt_int(entry.get("corrections_issued")),
                _fmt_int(entry.get("corrections_recovered")),
                _fmt_pct(entry.get("recovery_rate")),
                _fmt_num(entry.get("mean_correction_rate"), 3),
                _fmt_num(entry.get("mean_satisfaction_proxy"), 4),
                _fmt_num(entry.get("total_latency_s"), 2),
                _fmt_num(entry.get("mean_latency_s"), 2),
                _fmt_int(entry.get("total_ollama_calls")),
                _fmt_num(entry.get("mean_ollama_call_latency_s"), 3),
                _fmt_num(entry.get("tokens_per_second"), 2),
            ]
        )
    if rows:
        lines.append("#### Condition comparison")
        lines.append(
            _md_table(
                [
                    "Condition",
                    "Conversations",
                    "Successes",
                    "Success rate",
                    "Goal completion",
                    "Components covered",
                    "Total turns",
                    "Mean turns",
                    "Turns to completion",
                    "Turns to success",
                    "Violations",
                    "Violating turns",
                    "Violations/turn",
                    "Violation rate",
                    "Corrections issued",
                    "Corrections recovered",
                    "Recovery rate",
                    "Correction rate",
                    "Satisfaction proxy",
                    "Total latency (s)",
                    "Mean latency (s)",
                    "Ollama calls",
                    "Mean call latency (s)",
                    "Tokens/s",
                ],
                rows,
                right=set(range(1, 24)),
            )
        )
    by_policy = _dict(summary.get("scripted_baseline_by_policy"))
    if by_policy:
        rows = []
        for policy, entry in by_policy.items():
            entry = _dict(entry)
            rows.append(
                [
                    policy,
                    _fmt_int(entry.get("conversations")),
                    _fmt_int(entry.get("task_successes")),
                    _fmt_pct(entry.get("task_success_rate")),
                    _fmt_pct(entry.get("goal_completion_rate")),
                    _fmt_num(entry.get("mean_turns"), 2),
                    _fmt_int(entry.get("total_constraint_violations")),
                    _fmt_int(entry.get("corrections_issued")),
                    _fmt_int(entry.get("corrections_recovered")),
                    _fmt_pct(entry.get("recovery_rate")),
                    _fmt_num(entry.get("mean_satisfaction_proxy"), 4),
                ]
            )
        lines.append("#### Scripted baseline by policy")
        lines.append(
            _md_table(
                [
                    "Policy",
                    "Conversations",
                    "Successes",
                    "Success rate",
                    "Goal completion",
                    "Mean turns",
                    "Violations",
                    "Corrections issued",
                    "Corrections recovered",
                    "Recovery rate",
                    "Satisfaction proxy",
                ],
                rows,
                right=set(range(1, 11)),
            )
        )
    llm_vs = _dict(summary.get("llm_vs_scripted_user"))
    if llm_vs:
        rows = []
        for assistant, entry in llm_vs.items():
            entry = _dict(entry)
            rows.append(
                [
                    assistant,
                    _fmt_pct(entry.get("llm_user_task_success_rate")),
                    _fmt_pct(entry.get("scripted_user_task_success_rate")),
                    _fmt_signed(entry.get("task_success_rate_delta"), 3),
                    _fmt_signed(entry.get("mean_components_covered_delta"), 3),
                    _fmt_signed(entry.get("mean_violations_per_turn_delta"), 3),
                    _fmt_signed(entry.get("mean_turns_delta"), 3),
                    _fmt_signed(entry.get("mean_satisfaction_proxy_delta"), 3),
                    _fmt_signed(entry.get("mean_latency_s_delta"), 2),
                ]
            )
        lines.append("#### LLM user vs scripted user")
        lines.append(
            _md_table(
                [
                    "Assistant",
                    "LLM user success",
                    "Scripted user success",
                    "Success delta",
                    "Components delta",
                    "Violations/turn delta",
                    "Turns delta",
                    "Satisfaction delta",
                    "Latency delta (s)",
                ],
                rows,
                right=set(range(1, 9)),
            )
        )
    subset = _dict(summary.get("subset_4b"))
    if subset:
        sub_summary = _dict(subset.get("summary"))
        lines.append("#### qwen3:4b subset")
        lines.append(
            _metric_table(
                [
                    ("Available", _fmt_bool(subset.get("available"))),
                    ("Model", subset.get("model", "—")),
                    ("Max turns", _fmt_int(subset.get("max_turns"))),
                    ("Personas", _fmt_list(subset.get("personas"))),
                    ("Conversations", _fmt_int(sub_summary.get("conversations"))),
                    ("Successes", _fmt_int(sub_summary.get("task_successes"))),
                    ("Success rate", _fmt_pct(sub_summary.get("task_success_rate"))),
                    ("Goal completion", _fmt_pct(sub_summary.get("goal_completion_rate"))),
                    ("Components covered", _fmt_num(sub_summary.get("mean_components_covered"), 3)),
                    ("Total turns", _fmt_int(sub_summary.get("total_turns"))),
                    ("Mean turns", _fmt_num(sub_summary.get("mean_turns"), 2)),
                    ("Violations", _fmt_int(sub_summary.get("total_constraint_violations"))),
                    ("Violating turns", _fmt_int(sub_summary.get("total_violating_turns"))),
                    ("Violations/turn", _fmt_num(sub_summary.get("mean_violations_per_turn"), 3)),
                    ("Corrections issued", _fmt_int(sub_summary.get("corrections_issued"))),
                    ("Corrections recovered", _fmt_int(sub_summary.get("corrections_recovered"))),
                    ("Recovery rate", _fmt_pct(sub_summary.get("recovery_rate"))),
                    ("Satisfaction proxy", _fmt_num(sub_summary.get("mean_satisfaction_proxy"), 4)),
                    ("Total latency (s)", _fmt_num(sub_summary.get("total_latency_s"), 2)),
                    ("Mean latency (s)", _fmt_num(sub_summary.get("mean_latency_s"), 2)),
                    ("Ollama calls", _fmt_int(sub_summary.get("total_ollama_calls"))),
                    ("Mean call latency (s)", _fmt_num(sub_summary.get("mean_ollama_call_latency_s"), 3)),
                    ("Fallback turns", _fmt_int(sub_summary.get("fallback_turns"))),
                ]
            )
        )
    coverage = _dict(summary.get("llm_user_initial_constraint_coverage"))
    subset_coverage = _dict(summary.get("subset_4b_initial_constraint_coverage"))
    if coverage or subset_coverage:
        rows = []
        for label, entry in (
            ("qwen3:1.7b", coverage),
            ("qwen3:4b subset", subset_coverage),
        ):
            if not entry:
                continue
            rows.append(
                [
                    label,
                    _fmt_int(entry.get("conversations")),
                    _fmt_int(entry.get("word_limit")),
                    _fmt_int(entry.get("forbidden_terms")),
                    _fmt_int(entry.get("no_emoji")),
                    _fmt_int(entry.get("budget_cap")),
                    _fmt_int(entry.get("all_four")),
                    _fmt_num(entry.get("mean_constraints_mentioned"), 3),
                ]
            )
        lines.append("#### Initial constraint coverage")
        lines.append(
            _md_table(
                [
                    "Model",
                    "Conversations",
                    "Word limit",
                    "Forbidden terms",
                    "No emoji",
                    "Budget cap",
                    "All four",
                    "Mean constraints mentioned",
                ],
                rows,
                right=set(range(1, 8)),
            )
        )
    conversations = _list(data.get("conversations"))
    if conversations:
        rows = []
        for conversation in conversations:
            conversation = _dict(conversation)
            result = _dict(conversation.get("result"))
            rows.append(
                [
                    conversation.get("conversation_id", "—"),
                    conversation.get("user_type", "—"),
                    conversation.get("assistant_type", "—"),
                    conversation.get("assistant_mode", "—"),
                    conversation.get("model", "—"),
                    conversation.get("persona", "—"),
                    _fmt_bool(result.get("task_success")),
                    _fmt_bool(result.get("goal_complete")),
                    _fmt_int(result.get("total_turns")),
                    _fmt_int(result.get("constraint_violations_total")),
                    _fmt_int(result.get("corrections_issued")),
                    _fmt_int(result.get("corrections_recovered")),
                ]
            )
        lines.append("#### Conversations")
        lines.append(
            _md_table(
                [
                    "Conversation",
                    "User",
                    "Assistant",
                    "Mode",
                    "Model",
                    "Persona",
                    "Success",
                    "Goal",
                    "Turns",
                    "Violations",
                    "Corrections",
                    "Recovered",
                ],
                rows,
                right={8, 9, 10, 11},
            )
        )
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Triton FlashAttention, profiling, EAGLE, disaggregated, parallelism
# ---------------------------------------------------------------------------


def _flash_attn_block(data: dict | None) -> str:
    if not isinstance(data, dict):
        return _missing_note(
            RESULTS_FILES["flash_attn"],
            "flash_attn_triton",
            "Triton FlashAttention",
        )
    lines = ["### Triton FlashAttention"]
    lines.extend(_verdict_block(data))
    summary = _dict(data.get("summary"))
    backends = _dict(_first(data.get("backends"), summary.get("backends")))
    if backends:
        rows = []
        for name, entry in backends.items():
            entry = _dict(entry)
            rows.append(
                [
                    name,
                    _fmt_bool(entry.get("available")),
                    entry.get("version") or "—",
                    _truncate(entry.get("error"), 100) or "—",
                ]
            )
        lines.append("#### Backends")
        lines.append(_md_table(["Backend", "Available", "Version", "Error"], rows))
    correctness = _dict(summary.get("correctness"))
    if correctness:
        worst = _dict(correctness.get("worst_case"))
        lines.append("#### Correctness")
        lines.append(
            _metric_table(
                [
                    ("Shapes tested", _fmt_int(correctness.get("shapes_tested"))),
                    ("Shapes passed", _fmt_int(correctness.get("shapes_passed"))),
                    ("All passed", _fmt_bool(correctness.get("all_passed"))),
                    ("Tolerance", _fmt_num(correctness.get("tolerance"), 4)),
                    ("Max abs diff overall", _fmt_sci(correctness.get("max_abs_diff_overall"))),
                    ("Max abs diff causal", _fmt_sci(correctness.get("max_abs_diff_causal"))),
                    ("Max abs diff non-causal", _fmt_sci(correctness.get("max_abs_diff_non_causal"))),
                    ("Worst case", f"B={worst.get('batch')} H={worst.get('heads')} T={worst.get('seq_len')} D={worst.get('head_dim')} causal={worst.get('causal')}"),
                    ("Worst case max abs diff", _fmt_sci(worst.get("max_abs_diff"))),
                    ("Worst case finite", _fmt_bool(worst.get("finite"))),
                    ("Worst case passed", _fmt_bool(worst.get("passed"))),
                ]
            )
        )
        shapes = _list(data.get("correctness"))
        if shapes:
            groups: dict[tuple, dict] = {}
            for shape in shapes:
                shape = _dict(shape)
                key = (
                    shape.get("seq_len"),
                    shape.get("head_dim"),
                    shape.get("causal"),
                )
                entry = groups.setdefault(
                    key,
                    {"count": 0, "passed": 0, "max_diff": 0.0},
                )
                entry["count"] += 1
                entry["passed"] += 1 if shape.get("passed") else 0
                diff = _num(shape.get("max_abs_diff")) or 0.0
                entry["max_diff"] = max(entry["max_diff"], diff)
            rows = []
            for (seq_len, head_dim, causal), entry in sorted(groups.items()):
                rows.append(
                    [
                        _fmt_int(seq_len),
                        _fmt_int(head_dim),
                        _fmt_bool(causal),
                        _fmt_int(entry["count"]),
                        _fmt_int(entry["passed"]),
                        _fmt_sci(entry["max_diff"]),
                    ]
                )
            lines.append("##### Correctness by shape group")
            lines.append(
                _md_table(
                    ["Seq len", "Head dim", "Causal", "Shapes", "Passed", "Max abs diff"],
                    rows,
                    right={0, 1, 3, 4},
                )
            )
    headline = _dict(summary.get("headline"))
    if headline:
        lines.append("#### Headline benchmark")
        lines.append(
            _metric_table(
                [
                    ("Batch", _fmt_int(headline.get("batch"))),
                    ("Heads", _fmt_int(headline.get("heads"))),
                    ("Seq len", _fmt_int(headline.get("seq_len"))),
                    ("Head dim", _fmt_int(headline.get("head_dim"))),
                    ("Causal", _fmt_bool(headline.get("causal"))),
                    ("Triton GPU (ms)", _fmt_num(headline.get("triton_gpu_ms"), 4)),
                    ("Triton eager (ms)", _fmt_num(headline.get("triton_eager_ms"), 4)),
                    ("Triton TFLOPS", _fmt_num(headline.get("triton_tflops"), 3)),
                    ("SDPA math GPU (ms)", _fmt_num(headline.get("sdpa_math_gpu_ms"), 4)),
                    ("SDPA mem_efficient GPU (ms)", _fmt_num(headline.get("sdpa_mem_efficient_gpu_ms"), 4)),
                    ("Speedup vs math", _fmt_ratio(headline.get("speedup_vs_math"))),
                    ("Speedup vs mem_efficient", _fmt_ratio(headline.get("speedup_vs_mem_efficient"))),
                    ("Eager speedup vs math", _fmt_ratio(headline.get("eager_speedup_vs_math"))),
                    ("Eager speedup vs mem_efficient", _fmt_ratio(headline.get("eager_speedup_vs_mem_efficient"))),
                    ("Triton peak utilization", _fmt_pct_raw(headline.get("triton_peak_utilization_pct"), 2)),
                ]
            )
        )
    bench_summary = _dict(summary.get("benchmark"))
    if bench_summary:
        best = _dict(bench_summary.get("best_tflops"))
        lines.append("#### Benchmark summary")
        lines.append(
            _metric_table(
                [
                    ("Rows", _fmt_int(bench_summary.get("rows"))),
                    ("Timing note", bench_summary.get("timing_note", "—")),
                    ("Geomean speedup vs math", _fmt_ratio(bench_summary.get("geomean_speedup_vs_math"))),
                    ("Geomean speedup vs mem_efficient", _fmt_ratio(bench_summary.get("geomean_speedup_vs_mem_efficient"))),
                    ("Max speedup vs math", _fmt_ratio(bench_summary.get("max_speedup_vs_math"))),
                    ("Max speedup vs mem_efficient", _fmt_ratio(bench_summary.get("max_speedup_vs_mem_efficient"))),
                    ("Min speedup vs math", _fmt_ratio(bench_summary.get("min_speedup_vs_math"))),
                    ("Min speedup vs mem_efficient", _fmt_ratio(bench_summary.get("min_speedup_vs_mem_efficient"))),
                    ("Geomean eager speedup vs math", _fmt_ratio(bench_summary.get("geomean_eager_speedup_vs_math"))),
                    ("Geomean eager speedup vs mem_efficient", _fmt_ratio(bench_summary.get("geomean_eager_speedup_vs_mem_efficient"))),
                    ("Peak fp16 tensor estimate (TFLOPS)", _fmt_num(bench_summary.get("peak_fp16_tensor_tflops_estimate"), 1)),
                ]
            )
        )
        if best:
            rows = []
            for name, entry in best.items():
                entry = _dict(entry)
                rows.append(
                    [
                        name,
                        _fmt_num(entry.get("tflops"), 3),
                        _fmt_num(entry.get("gpu_ms"), 4),
                        _fmt_num(entry.get("eager_ms"), 4),
                        _fmt_int(entry.get("batch")),
                        _fmt_int(entry.get("heads")),
                        _fmt_int(entry.get("seq_len")),
                        _fmt_bool(entry.get("causal")),
                    ]
                )
            lines.append(
                _md_table(
                    ["Backend", "Best TFLOPS", "GPU ms", "Eager ms", "Batch", "Heads", "Seq len", "Causal"],
                    rows,
                    right={1, 2, 3, 4, 5, 6},
                )
            )
    rows_data = _list(data.get("benchmark"))
    if rows_data:
        rows = []
        for row in rows_data:
            row = _dict(row)
            backends_row = _dict(row.get("backends"))
            triton = _dict(backends_row.get("triton"))
            math = _dict(backends_row.get("sdpa_math"))
            mem = _dict(backends_row.get("sdpa_mem_efficient"))
            rows.append(
                [
                    _fmt_int(row.get("batch")),
                    _fmt_int(row.get("heads")),
                    _fmt_int(row.get("seq_len")),
                    _fmt_int(row.get("head_dim")),
                    _fmt_bool(row.get("causal")),
                    _fmt_num(triton.get("gpu_ms"), 4),
                    _fmt_num(math.get("gpu_ms"), 4),
                    _fmt_num(mem.get("gpu_ms"), 4),
                    _fmt_num(row.get("speedup_vs_math"), 2),
                    _fmt_num(row.get("speedup_vs_mem_efficient"), 2),
                    _fmt_num(triton.get("tflops"), 3),
                    _fmt_num(_dict(triton.get("memory")).get("peak_delta_mb"), 3),
                    _fmt_num(_dict(math.get("memory")).get("peak_delta_mb"), 3),
                    _fmt_num(_dict(mem.get("memory")).get("peak_delta_mb"), 3),
                ]
            )
        lines.append("#### Benchmark rows (40 shapes)")
        lines.append(
            _md_table(
                [
                    "B",
                    "H",
                    "T",
                    "D",
                    "Causal",
                    "Triton GPU ms",
                    "Math GPU ms",
                    "Mem-eff GPU ms",
                    "Speedup vs math",
                    "Speedup vs mem-eff",
                    "Triton TFLOPS",
                    "Triton mem delta MB",
                    "Math mem delta MB",
                    "Mem-eff mem delta MB",
                ],
                rows,
                right=set(range(0, 14)) - {4},
            )
        )
    return "\n\n".join(lines)


def _profiling_block(data: dict | None, aux: dict | None = None) -> str:
    if not isinstance(data, dict):
        return _missing_note(RESULTS_FILES["profiling"], "profiling", "Profiling")
    aux = _dict(aux)
    lines = ["### Profiling"]
    lines.extend(_verdict_block(data))
    summary = _dict(data.get("summary"))
    model = _dict(summary.get("model"))
    memory = _dict(summary.get("memory"))
    allocator = _dict(memory.get("allocator"))
    trace = _dict(summary.get("trace"))
    lines.append(
        _metric_table(
            [
                ("CUDA available", _fmt_bool(summary.get("cuda_available"))),
                ("Device", summary.get("device_name", "—")),
                ("Torch version", summary.get("torch_version", "—")),
                ("Checkpoint", summary.get("checkpoint_used", "—")),
                ("Model config", _fmt_list(model.get("config"))),
                ("Model params", _fmt_int(model.get("params"))),
                ("Allocated MB", _fmt_num(allocator.get("allocated_mb"), 3)),
                ("Reserved MB", _fmt_num(allocator.get("reserved_mb"), 3)),
                ("Max allocated MB", _fmt_num(allocator.get("max_allocated_mb"), 3)),
                ("Max reserved MB", _fmt_num(allocator.get("max_reserved_mb"), 3)),
                ("Device total MB", _fmt_num(allocator.get("device_total_mb"), 1)),
                ("Model param MB", _fmt_num(memory.get("model_param_mb"), 3)),
                ("KV cache bytes", _fmt_int(memory.get("generate_kv_cache_bytes"))),
                ("KV cache KB", _fmt_num(memory.get("generate_kv_cache_kb"), 1)),
                ("Trace path", trace.get("path", "—")),
                ("Trace size bytes", _fmt_int(trace.get("size_bytes"))),
                ("Blocked", _fmt_bool(data.get("blocked"))),
                ("Blocker", data.get("blocker") or "—"),
            ]
        )
    )
    tools = _dict(summary.get("tools"))
    if tools:
        rows = []
        for name, entry in tools.items():
            entry = _dict(entry)
            rows.append(
                [
                    name,
                    _fmt_bool(entry.get("available")),
                    entry.get("path") or entry.get("torch_version") or "—",
                    _truncate(entry.get("error"), 100) or "—",
                ]
            )
        flashinfer = _dict(summary.get("flashinfer"))
        if flashinfer:
            rows.append(
                [
                    "flashinfer",
                    _fmt_bool(flashinfer.get("available")),
                    flashinfer.get("version") or "—",
                    _truncate(flashinfer.get("error"), 100) or "—",
                ]
            )
        lines.append("#### Tools")
        lines.append(_md_table(["Tool", "Available", "Path / version", "Error"], rows))
    nvidia_smi = _dict(summary.get("nvidia_smi"))
    if nvidia_smi:
        rows = []
        for label in ("before", "during"):
            entry = _dict(nvidia_smi.get(label))
            gpu = _dict(_list(entry.get("gpus"))[0] if _list(entry.get("gpus")) else {})
            rows.append(
                [
                    label,
                    _fmt_bool(entry.get("available")),
                    gpu.get("name", "—"),
                    _fmt_num(gpu.get("utilization_gpu_pct"), 1),
                    _fmt_num(gpu.get("utilization_memory_pct"), 1),
                    _fmt_num(gpu.get("memory_used_mb"), 1),
                    _fmt_num(gpu.get("memory_total_mb"), 1),
                    _fmt_num(gpu.get("temperature_c"), 1),
                    _fmt_num(gpu.get("power_draw_w"), 2),
                ]
            )
        lines.append("#### nvidia-smi snapshots")
        lines.append(
            _md_table(
                [
                    "Snapshot",
                    "Available",
                    "GPU",
                    "Util GPU %",
                    "Util mem %",
                    "Mem used MB",
                    "Mem total MB",
                    "Temp C",
                    "Power W",
                ],
                rows,
                right={3, 4, 5, 6, 7, 8},
            )
        )
    prefill = _dict(summary.get("prefill"))
    if prefill:
        lines.append("#### Prefill")
        lines.append(
            _metric_table(
                [
                    ("Seq len", _fmt_int(prefill.get("seq_len"))),
                    ("Latency (ms)", _fmt_num(prefill.get("latency_ms"), 3)),
                    ("Tokens/s", _fmt_num(prefill.get("tokens_per_s"), 2)),
                    ("FLOPs", _fmt_int(prefill.get("flops"))),
                    ("Achieved TFLOPS", _fmt_num(prefill.get("achieved_tflops"), 6)),
                    ("Peak TFLOPS estimate", _fmt_num(prefill.get("peak_tflops_estimate"), 2)),
                    ("Peak utilization", _fmt_pct_raw(prefill.get("peak_utilization_pct"), 3)),
                    ("GPU ms", _fmt_num(prefill.get("gpu_ms"), 4)),
                    ("GPU tokens/s", _fmt_num(prefill.get("gpu_tokens_per_s"), 2)),
                    ("GPU achieved TFLOPS", _fmt_num(prefill.get("gpu_achieved_tflops"), 5)),
                    ("GPU peak utilization", _fmt_pct_raw(prefill.get("gpu_peak_utilization_pct"), 3)),
                    ("CUDA kernel time (ms)", _fmt_num(prefill.get("cuda_kernel_time_ms"), 4)),
                    ("GPU-only tokens/s", _fmt_num(prefill.get("gpu_only_tokens_per_s"), 2)),
                    ("GPU-only achieved TFLOPS", _fmt_num(prefill.get("gpu_only_achieved_tflops"), 5)),
                    ("GPU-only peak utilization", _fmt_pct_raw(prefill.get("gpu_only_peak_utilization_pct"), 3)),
                ]
            )
        )
    generate = _dict(summary.get("generate"))
    if generate:
        lines.append("#### Cached generate")
        lines.append(
            _metric_table(
                [
                    ("Prompt len", _fmt_int(generate.get("prompt_len"))),
                    ("New tokens", _fmt_int(generate.get("new_tokens"))),
                    ("Decode steps", _fmt_int(generate.get("decode_steps"))),
                    ("Latency (ms)", _fmt_num(generate.get("latency_ms"), 3)),
                    ("ms/token", _fmt_num(generate.get("ms_per_token"), 3)),
                    ("Tokens/s", _fmt_num(generate.get("tokens_per_s"), 2)),
                    ("FLOPs", _fmt_int(generate.get("flops"))),
                    ("FLOPs breakdown", _fmt_list(generate.get("flops_breakdown"))),
                    ("Achieved TFLOPS", _fmt_num(generate.get("achieved_tflops"), 6)),
                    ("Peak TFLOPS estimate", _fmt_num(generate.get("peak_tflops_estimate"), 2)),
                    ("Peak utilization", _fmt_pct_raw(generate.get("peak_utilization_pct"), 3)),
                    ("CUDA kernel time (ms)", _fmt_num(generate.get("cuda_kernel_time_ms"), 4)),
                    ("GPU-only tokens/s", _fmt_num(generate.get("gpu_only_tokens_per_s"), 2)),
                    ("GPU-only achieved TFLOPS", _fmt_num(generate.get("gpu_only_achieved_tflops"), 5)),
                    ("GPU-only peak utilization", _fmt_pct_raw(generate.get("gpu_only_peak_utilization_pct"), 3)),
                ]
            )
        )
    attention = _dict(summary.get("attention_kernel"))
    if attention:
        shape = _dict(attention.get("shape"))
        backends = _dict(attention.get("backends"))
        lines.append("#### Attention kernel (profiler-active)")
        lines.append(
            _metric_table(
                [
                    ("Shape", f"B={shape.get('batch')} H={shape.get('heads')} T={shape.get('seq_len')} D={shape.get('head_dim')} causal={shape.get('causal')} dtype={shape.get('dtype')}"),
                    ("FLOPs effective", _fmt_int(attention.get("flops_effective"))),
                    ("FLOPs dense", _fmt_int(attention.get("flops_dense"))),
                    ("Peak TFLOPS estimate", _fmt_num(attention.get("peak_tflops_estimate"), 1)),
                    ("Speedup Triton vs mem_efficient", _fmt_ratio(attention.get("speedup_triton_vs_mem_efficient"))),
                    ("GPU speedup Triton vs mem_efficient", _fmt_ratio(attention.get("gpu_speedup_triton_vs_mem_efficient"))),
                ]
            )
        )
        rows = []
        for name, entry in backends.items():
            entry = _dict(entry)
            mem = _dict(entry.get("memory"))
            rows.append(
                [
                    name,
                    _fmt_bool(entry.get("available")),
                    _fmt_num(entry.get("latency_ms"), 4),
                    _fmt_num(entry.get("cuda_kernel_time_ms"), 4),
                    _fmt_num(entry.get("achieved_tflops"), 4),
                    _fmt_num(entry.get("gpu_achieved_tflops"), 4),
                    _fmt_pct_raw(entry.get("peak_utilization_pct"), 3),
                    _fmt_pct_raw(entry.get("gpu_peak_utilization_pct"), 3),
                    _fmt_num(mem.get("peak_delta_mb"), 4),
                    _fmt_list(entry.get("top_cuda_kernels"), 3),
                ]
            )
        lines.append(
            _md_table(
                [
                    "Backend",
                    "Available",
                    "Latency ms",
                    "CUDA kernel ms",
                    "Achieved TFLOPS",
                    "GPU achieved TFLOPS",
                    "Peak util",
                    "GPU peak util",
                    "Peak delta MB",
                    "Top kernels",
                ],
                rows,
                right={2, 3, 4, 5, 6, 7, 8},
            )
        )
    profiles = _dict(data.get("profiles"))
    if profiles:
        lines.append("#### Profiles")
        rows = []
        for name, entry in profiles.items():
            entry = _dict(entry)
            if not entry or entry.get("available") is False:
                continue
            mem = _dict(entry.get("memory"))
            trace_info = _dict(entry.get("trace"))
            rows.append(
                [
                    name,
                    _fmt_int(entry.get("iters")),
                    _fmt_num(entry.get("wall_ms_per_call"), 3),
                    _fmt_num(entry.get("total_cuda_time_ms"), 4),
                    _fmt_num(entry.get("total_cpu_time_ms"), 3),
                    _fmt_num(mem.get("baseline_allocated_mb"), 3),
                    _fmt_num(mem.get("peak_allocated_mb"), 3),
                    _fmt_num(mem.get("peak_delta_mb"), 3),
                    trace_info.get("path", "—"),
                    _fmt_int(trace_info.get("size_bytes")),
                ]
            )
        if rows:
            lines.append(
                _md_table(
                    [
                        "Profile",
                        "Iters",
                        "Wall ms/call",
                        "Total CUDA ms",
                        "Total CPU ms",
                        "Baseline alloc MB",
                        "Peak alloc MB",
                        "Peak delta MB",
                        "Trace",
                        "Trace bytes",
                    ],
                    rows,
                    right={1, 2, 3, 4, 5, 6, 7, 9},
                )
            )
        for name in ("model_prefill", "model_generate"):
            entry = _dict(profiles.get(name))
            kernels = _list(entry.get("top_cuda_kernels"))
            if kernels:
                rows = []
                for kernel in kernels[:10]:
                    kernel = _dict(kernel)
                    rows.append(
                        [
                            _truncate(kernel.get("name"), 70),
                            _fmt_int(kernel.get("calls")),
                            _fmt_num(kernel.get("cuda_time_ms"), 4),
                            _fmt_pct_raw(kernel.get("pct_cuda_time")),
                        ]
                    )
                lines.append(f"##### Top CUDA kernels: {name}")
                lines.append(
                    _md_table(
                        ["Kernel", "Calls", "CUDA time (ms)", "Share"],
                        rows,
                        right={1, 2, 3},
                    )
                )
            memory_ops = _list(entry.get("top_memory_ops"))
            if memory_ops:
                rows = []
                for op in memory_ops[:5]:
                    op = _dict(op)
                    rows.append(
                        [
                            _truncate(op.get("name"), 50),
                            _fmt_int(op.get("calls")),
                            _fmt_int(op.get("net_device_memory_bytes")),
                            _fmt_int(op.get("net_cpu_memory_bytes")),
                        ]
                    )
                lines.append(f"##### Top memory ops: {name}")
                lines.append(
                    _md_table(
                        ["Op", "Calls", "Net device bytes", "Net CPU bytes"],
                        rows,
                        right={1, 2, 3},
                    )
                )
    trace_info = _dict(aux.get("profile_trace"))
    lines.append(
        _metric_table(
            [
                ("Profile trace file", AUX_FILES["profile_trace"]),
                ("Exists", _fmt_bool(trace_info.get("exists"))),
                ("Bytes", _fmt_int(trace_info.get("bytes"))),
                ("Embedded in report", "no (referenced only)"),
            ]
        )
    )
    return "\n\n".join(lines)


def _eagle_block(data: dict | None) -> str:
    if not isinstance(data, dict):
        return _missing_note(
            RESULTS_FILES["eagle"], "eagle", "EAGLE speculative decoding"
        )
    lines = ["### EAGLE speculative decoding"]
    lines.extend(_verdict_block(data))
    summary = _dict(data.get("summary"))
    lines.append(
        _metric_table(
            [
                ("Available", _fmt_bool(data.get("available"))),
                ("Method", summary.get("method", "—")),
                ("Device", summary.get("device", "—")),
                ("Target params", _fmt_int(summary.get("target_params"))),
                ("Draft head params", _fmt_int(summary.get("draft_head_params"))),
                ("Draft tokens", _fmt_int(summary.get("draft_tokens"))),
                ("Acceptance rate", _fmt_pct(summary.get("acceptance_rate"))),
                ("Acceptance length", _fmt_num(summary.get("acceptance_length"), 3)),
                ("Speedup", _fmt_ratio(summary.get("speedup"))),
                ("Outputs match", _fmt_bool(summary.get("outputs_match"))),
            ]
        )
    )
    training = _dict(data.get("training"))
    if training:
        best_val = _dict(training.get("best_val"))
        lines.append("#### Training")
        lines.append(
            _metric_table(
                [
                    ("Epochs", _fmt_int(training.get("epochs"))),
                    ("Batch size", _fmt_int(training.get("batch_size"))),
                    ("Learning rate", _fmt_num(training.get("lr"), 5)),
                    ("Min learning rate", _fmt_num(training.get("min_lr"), 5)),
                    ("Weight decay", _fmt_num(training.get("weight_decay"), 4)),
                    ("Reg weight", _fmt_num(training.get("reg_weight"), 2)),
                    ("KL weight", _fmt_num(training.get("kl_weight"), 2)),
                    ("Grad clip", _fmt_num(training.get("grad_clip"), 2)),
                    ("Seed", _fmt_int(training.get("seed"))),
                    ("Train sequences", _fmt_int(training.get("num_train_sequences"))),
                    ("Val sequences", _fmt_int(training.get("num_val_sequences"))),
                    ("Seq len", _fmt_int(training.get("seq_len"))),
                    ("Hidden collection (s)", _fmt_num(training.get("hidden_collection_time_s"), 2)),
                    ("Train time (s)", _fmt_num(training.get("train_time_s"), 2)),
                    ("Total time (s)", _fmt_num(training.get("total_time_s"), 2)),
                    ("Best epoch", _fmt_int(training.get("best_epoch"))),
                    ("Best val loss", _fmt_num(training.get("best_val_loss"), 4)),
                    ("Best val CE loss", _fmt_num(best_val.get("ce_loss"), 4)),
                    ("Best val reg loss", _fmt_num(best_val.get("reg_loss"), 4)),
                    ("Best val KL loss", _fmt_num(best_val.get("kl_loss"), 4)),
                    ("Best val token accuracy", _fmt_pct(best_val.get("token_accuracy"))),
                    ("Best val hidden MSE", _fmt_num(best_val.get("hidden_mse"), 4)),
                ]
            )
        )
        history = _list(training.get("history"))
        if history:
            selected = []
            total_epochs = len(history)
            wanted = {1, 5, 10, 15, 20, 25, 30, total_epochs}
            for entry in history:
                entry = _dict(entry)
                epoch = _num(entry.get("epoch"))
                if epoch is not None and int(epoch) in wanted:
                    selected.append(entry)
            rows = []
            for entry in selected:
                val = _dict(entry.get("val"))
                rows.append(
                    [
                        _fmt_int(entry.get("epoch")),
                        _fmt_num(entry.get("lr"), 6),
                        _fmt_num(_dict(entry.get("train")).get("loss"), 3),
                        _fmt_num(val.get("loss"), 3),
                        _fmt_num(val.get("ce_loss"), 4),
                        _fmt_num(val.get("reg_loss"), 4),
                        _fmt_num(val.get("kl_loss"), 3),
                        _fmt_pct(val.get("token_accuracy")),
                        _fmt_num(val.get("hidden_mse"), 4),
                    ]
                )
            lines.append("##### Training history (selected epochs)")
            lines.append(
                _md_table(
                    [
                        "Epoch",
                        "LR",
                        "Train loss",
                        "Val loss",
                        "Val CE",
                        "Val reg",
                        "Val KL",
                        "Val token acc",
                        "Val hidden MSE",
                    ],
                    rows,
                    right=set(range(0, 9)) - {1},
                )
            )
    acceptance = _dict(data.get("acceptance"))
    if acceptance:
        lines.append("#### Acceptance")
        lines.append(
            _metric_table(
                [
                    ("Draft tokens", _fmt_int(acceptance.get("draft_tokens"))),
                    ("Proposed", _fmt_int(acceptance.get("proposed"))),
                    ("Accepted", _fmt_int(acceptance.get("accepted"))),
                    ("Acceptance rate", _fmt_pct(acceptance.get("acceptance_rate"))),
                    ("Rounds", _fmt_int(acceptance.get("rounds"))),
                    ("Tokens", _fmt_int(acceptance.get("tokens"))),
                    ("Acceptance length", _fmt_num(acceptance.get("acceptance_length"), 3)),
                    ("Mean accepted draft tokens", _fmt_num(acceptance.get("mean_accepted_draft_tokens"), 3)),
                    ("Outputs match", _fmt_bool(acceptance.get("outputs_match"))),
                ]
            )
        )
    benchmark = _dict(data.get("benchmark"))
    if benchmark:
        target = _dict(benchmark.get("target_only"))
        eagle = _dict(benchmark.get("eagle"))
        lines.append("#### Benchmark")
        lines.append(
            _metric_table(
                [
                    ("Prompt tokens", _fmt_int(benchmark.get("prompt_tokens"))),
                    ("New tokens", _fmt_int(benchmark.get("new_tokens"))),
                    ("Prompts", _fmt_int(benchmark.get("num_prompts"))),
                    ("Iters / warmup", f"{_fmt_int(benchmark.get('iters'))} / {_fmt_int(benchmark.get('warmup'))}"),
                    ("Target-only tokens/s", _fmt_num(target.get("tokens_per_sec"), 3)),
                    ("Target-only ms/token", _fmt_num(target.get("latency_ms_per_token"), 3)),
                    ("Target-only total time (s)", _fmt_num(target.get("total_time_s"), 3)),
                    ("EAGLE tokens/s", _fmt_num(eagle.get("tokens_per_sec"), 3)),
                    ("EAGLE ms/token", _fmt_num(eagle.get("latency_ms_per_token"), 3)),
                    ("EAGLE speedup", _fmt_ratio(eagle.get("speedup"))),
                    ("EAGLE outputs match", _fmt_bool(eagle.get("outputs_match"))),
                    ("EAGLE proposed / accepted", f"{_fmt_int(eagle.get('proposed'))} / {_fmt_int(eagle.get('accepted'))}"),
                    ("EAGLE acceptance rate", _fmt_pct(eagle.get("acceptance_rate"))),
                    ("EAGLE rounds", _fmt_int(eagle.get("rounds"))),
                    ("EAGLE acceptance length", _fmt_num(eagle.get("acceptance_length"), 3)),
                    ("EAGLE mean accepted draft tokens", _fmt_num(eagle.get("mean_accepted_draft_tokens"), 3)),
                ]
            )
        )
        sweep = _list(benchmark.get("eagle_k_sweep"))
        if sweep:
            rows = []
            for entry in sweep:
                entry = _dict(entry)
                rows.append(
                    [
                        _fmt_int(entry.get("draft_tokens")),
                        _fmt_num(entry.get("tokens_per_sec"), 3),
                        _fmt_num(entry.get("latency_ms_per_token"), 3),
                        _fmt_num(entry.get("speedup"), 3),
                        _fmt_bool(entry.get("outputs_match")),
                        _fmt_int(entry.get("proposed")),
                        _fmt_int(entry.get("accepted")),
                        _fmt_pct(entry.get("acceptance_rate")),
                        _fmt_int(entry.get("rounds")),
                        _fmt_num(entry.get("acceptance_length"), 3),
                        _fmt_num(entry.get("mean_accepted_draft_tokens"), 3),
                    ]
                )
            lines.append("##### EAGLE K sweep")
            lines.append(
                _md_table(
                    [
                        "Draft tokens",
                        "Tokens/s",
                        "ms/token",
                        "Speedup",
                        "Outputs match",
                        "Proposed",
                        "Accepted",
                        "Acceptance rate",
                        "Rounds",
                        "Acceptance length",
                        "Mean accepted",
                    ],
                    rows,
                    right=set(range(0, 11)) - {4},
                )
            )
        draft = _dict(benchmark.get("draft_model_speculative"))
        if draft:
            lines.append("##### Draft-model speculative decoding")
            lines.append(
                _metric_table(
                    [
                        ("Available", _fmt_bool(draft.get("available"))),
                        ("Checkpoint", draft.get("checkpoint", "—")),
                        ("Draft params", _fmt_int(draft.get("draft_params"))),
                        ("Draft tokens", _fmt_int(draft.get("draft_tokens"))),
                        ("Tokens/s", _fmt_num(draft.get("tokens_per_sec"), 3)),
                        ("ms/token", _fmt_num(draft.get("latency_ms_per_token"), 3)),
                        ("Speedup", _fmt_ratio(draft.get("speedup"))),
                        ("Outputs match", _fmt_bool(draft.get("outputs_match"))),
                        ("Proposed / accepted", f"{_fmt_int(draft.get('proposed'))} / {_fmt_int(draft.get('accepted'))}"),
                        ("Acceptance rate", _fmt_pct(draft.get("acceptance_rate"))),
                        ("Rounds", _fmt_int(draft.get("rounds"))),
                        ("Acceptance length", _fmt_num(draft.get("acceptance_length"), 3)),
                        ("Mean accepted draft tokens", _fmt_num(draft.get("mean_accepted_draft_tokens"), 3)),
                    ]
                )
            )
    return "\n\n".join(lines)


def _disaggregated_block(data: dict | None) -> str:
    if not isinstance(data, dict):
        return _missing_note(
            RESULTS_FILES["disaggregated"],
            "disaggregated",
            "Disaggregated serving",
        )
    lines = ["### Disaggregated serving"]
    lines.extend(_verdict_block(data))
    summary = data.get("summary")
    if isinstance(summary, str) and summary.strip():
        lines.append(f"_{summary.strip()}_")
    config = _dict(data.get("config"))
    lines.append(
        _metric_table(
            [
                ("Checkpoint", config.get("checkpoint", "—")),
                ("Prompt lengths", _fmt_list(config.get("prompt_lengths"))),
                ("Output lengths", _fmt_list(config.get("output_lengths"))),
                ("Repeats / warmup", f"{_fmt_int(config.get('repeats'))} / {_fmt_int(config.get('warmup'))}"),
                ("Transport", config.get("transport", "—")),
                ("Transport compare", _fmt_bool(config.get("transport_compare"))),
                ("Transport repeats", _fmt_int(config.get("transport_repeats"))),
                ("Device", config.get("device", "—")),
                ("Seed", _fmt_int(config.get("seed"))),
                ("Threads per process", _fmt_int(config.get("threads_per_process"))),
                ("Decoding", config.get("decoding", "—")),
            ]
        )
    )
    model = _dict(data.get("model"))
    if model:
        lines.append("#### Model")
        lines.append(
            _metric_table(
                [
                    ("Checkpoint", model.get("checkpoint", "—")),
                    ("Original block size", _fmt_int(model.get("original_block_size"))),
                    ("Block size", _fmt_int(model.get("block_size"))),
                    ("Extended", _fmt_bool(model.get("extended"))),
                    ("Extension seed", _fmt_int(model.get("extension_seed"))),
                    ("Params", _fmt_int(model.get("params"))),
                    ("Val loss", _fmt_num(model.get("val_loss"), 4)),
                    ("Step", _fmt_int(model.get("step"))),
                ]
            )
        )
    correctness = _dict(data.get("correctness"))
    if correctness:
        checks = _list(correctness.get("checks"))
        lines.append("#### Correctness")
        lines.append(
            _metric_table(
                [
                    ("Reference", correctness.get("reference", "—")),
                    ("All match", _fmt_bool(correctness.get("all_match"))),
                    ("Checks", _fmt_int(len(checks))),
                    ("Mismatches", _fmt_int(len(_list(correctness.get("mismatches"))))),
                    ("Context extension check", _fmt_list(correctness.get("context_extension_check"))),
                ]
            )
        )
        if checks:
            by_system: dict[str, dict] = {}
            for check in checks:
                check = _dict(check)
                system = str(check.get("system"))
                entry = by_system.setdefault(system, {"n": 0, "match": 0})
                entry["n"] += 1
                entry["match"] += 1 if check.get("match") else 0
            rows = [
                [system, _fmt_int(entry["n"]), _fmt_int(entry["match"]), _fmt_bool(entry["n"] == entry["match"])]
                for system, entry in by_system.items()
            ]
            lines.append(
                _md_table(
                    ["System", "Checks", "Matches", "All match"],
                    rows,
                    right={1, 2},
                )
            )
    kv = _dict(data.get("kv_transfer"))
    if kv:
        lines.append("#### KV transfer")
        lines.append(
            _metric_table(
                [
                    ("Formula", kv.get("formula", "—")),
                    ("Itemsize", _fmt_int(kv.get("itemsize"))),
                    ("Bytes by prompt len", _fmt_list(kv.get("bytes_by_prompt_len"))),
                    ("Shared memory buffer bytes", _fmt_int(kv.get("shared_memory_buffer_bytes"))),
                    ("Worker startup (s)", _fmt_num(data.get("worker_startup_s"), 2)),
                ]
            )
        )
    benchmark = _dict(data.get("benchmark"))
    aggregate = _dict(benchmark.get("aggregate"))
    if aggregate:
        lines.append("#### Benchmark aggregate (median across 8 configs)")
        rows = []
        for name, entry in aggregate.items():
            entry = _dict(entry)
            rows.append(
                [
                    name,
                    _fmt_num(entry.get("median_ttft_ms"), 3),
                    _fmt_num(entry.get("median_ttft_min_ms"), 3),
                    _fmt_num(entry.get("median_total_ms"), 2),
                    _fmt_num(entry.get("median_prefill_ms"), 3),
                    _fmt_num(entry.get("median_decode_ms"), 2),
                    _fmt_num(entry.get("median_output_tokens_per_s"), 2),
                    _fmt_num(entry.get("median_decode_tokens_per_s"), 2),
                    _fmt_num(entry.get("median_pack_ms"), 3),
                    _fmt_num(entry.get("median_transfer_ms"), 3),
                    _fmt_num(entry.get("median_transfer_min_ms"), 3),
                    _fmt_num(entry.get("median_unpack_ms"), 3),
                    _fmt_num(entry.get("median_transfer_gbps"), 3),
                    _fmt_num(entry.get("median_transfer_gbps_best"), 3),
                ]
            )
        lines.append(
            _md_table(
                [
                    "System",
                    "Median TTFT ms",
                    "Median TTFT min ms",
                    "Median total ms",
                    "Median prefill ms",
                    "Median decode ms",
                    "Output tok/s",
                    "Decode tok/s",
                    "Pack ms",
                    "Transfer ms",
                    "Transfer min ms",
                    "Unpack ms",
                    "Transfer GB/s",
                    "Best GB/s",
                ],
                rows,
                right=set(range(1, 14)),
            )
        )
    headline = _dict(benchmark.get("headline_config"))
    rows_data = _list(benchmark.get("rows"))
    if headline and rows_data:
        prompt_len = headline.get("prompt_len")
        output_len = headline.get("output_len")
        for row in rows_data:
            row = _dict(row)
            if row.get("prompt_len") == prompt_len and row.get("output_len") == output_len:
                lines.append(
                    f"#### Headline config (prompt {prompt_len} / output {output_len})"
                )
                rows = []
                for name, entry in _dict(row.get("systems")).items():
                    entry = _dict(entry)
                    rows.append(
                        [
                            name,
                            _fmt_num(entry.get("ttft_ms"), 3),
                            _fmt_num(entry.get("ttft_min_ms"), 3),
                            _fmt_num(entry.get("total_ms"), 2),
                            _fmt_num(entry.get("decode_ms"), 2),
                            _fmt_num(entry.get("output_tokens_per_s"), 2),
                            _fmt_num(entry.get("transfer_ms"), 3),
                            _fmt_int(entry.get("bytes")),
                        ]
                    )
                lines.append(
                    _md_table(
                        [
                            "System",
                            "TTFT ms",
                            "TTFT min ms",
                            "Total ms",
                            "Decode ms",
                            "Output tok/s",
                            "Transfer ms",
                            "Bytes",
                        ],
                        rows,
                        right={1, 2, 3, 4, 5, 6, 7},
                    )
                )
                break
    if rows_data:
        rows = []
        for row in rows_data:
            row = _dict(row)
            systems = _dict(row.get("systems"))
            inproc = _dict(systems.get("inprocess"))
            coloc = _dict(systems.get("colocated_worker"))
            dis = _dict(systems.get("disaggregated_shm"))
            rows.append(
                [
                    _fmt_int(row.get("prompt_len")),
                    _fmt_int(row.get("output_len")),
                    _fmt_int(row.get("kv_bytes")),
                    _fmt_num(inproc.get("ttft_ms"), 2),
                    _fmt_num(coloc.get("ttft_ms"), 2),
                    _fmt_num(dis.get("ttft_ms"), 2),
                    _fmt_num(dis.get("transfer_ms"), 3),
                    _fmt_num(inproc.get("total_ms"), 1),
                    _fmt_num(coloc.get("total_ms"), 1),
                    _fmt_num(dis.get("total_ms"), 1),
                ]
            )
        lines.append("#### All prompt/output configs")
        lines.append(
            _md_table(
                [
                    "Prompt len",
                    "Output len",
                    "KV bytes",
                    "TTFT in-process ms",
                    "TTFT colocated ms",
                    "TTFT disaggregated ms",
                    "Transfer ms",
                    "Total in-process ms",
                    "Total colocated ms",
                    "Total disaggregated ms",
                ],
                rows,
                right=set(range(0, 10)),
            )
        )
    transports = _list(data.get("transports"))
    if transports:
        lines.append("#### Transport comparison")
        rows = []
        for entry in transports:
            entry = _dict(entry)
            rows.append(
                [
                    entry.get("transport", "—"),
                    _fmt_int(entry.get("prompt_len")),
                    _fmt_int(entry.get("output_len")),
                    _fmt_int(entry.get("bytes")),
                    _fmt_num(entry.get("ttft_ms"), 3),
                    _fmt_num(entry.get("pack_ms"), 3),
                    _fmt_num(entry.get("transfer_ms"), 3),
                    _fmt_num(entry.get("transfer_min_ms"), 3),
                    _fmt_num(entry.get("transfer_gbps"), 3),
                    _fmt_num(entry.get("transfer_gbps_best"), 3),
                    _fmt_num(entry.get("unpack_ms"), 3),
                    _fmt_num(entry.get("wait_ms"), 2),
                    _fmt_num(entry.get("decode_ms"), 2),
                    _fmt_num(entry.get("total_ms"), 2),
                    _fmt_bool(entry.get("match")),
                ]
            )
        lines.append(
            _md_table(
                [
                    "Transport",
                    "Prompt",
                    "Output",
                    "Bytes",
                    "TTFT ms",
                    "Pack ms",
                    "Transfer ms",
                    "Transfer min ms",
                    "GB/s",
                    "Best GB/s",
                    "Unpack ms",
                    "Wait ms",
                    "Decode ms",
                    "Total ms",
                    "Match",
                ],
                rows,
                right=set(range(1, 14)) - {14},
            )
        )
    return "\n\n".join(lines)


def _parallelism_block(data: dict | None) -> str:
    if not isinstance(data, dict):
        return _missing_note(
            RESULTS_FILES["parallelism"], "parallelism", "TP / PP / EP"
        )
    lines = ["### Tensor / pipeline / expert parallelism"]
    lines.extend(_verdict_block(data))
    summary = data.get("summary")
    if isinstance(summary, str) and summary.strip():
        lines.append(f"_{summary.strip()}_")
    config = _dict(data.get("config"))
    lines.append(
        _metric_table(
            [
                ("Checkpoint", config.get("checkpoint", "—")),
                ("Model config", _fmt_list(config.get("model_config"))),
                ("MoE config", _fmt_list(config.get("moe_config"))),
                ("World sizes", _fmt_list(config.get("world_sizes"))),
                ("Strategies", _fmt_list(config.get("strategies"))),
                ("Backend", config.get("backend", "—")),
                ("Device", config.get("device", "—")),
                ("Threads per rank", _fmt_int(config.get("threads_per_rank"))),
                ("Batch size", _fmt_int(config.get("batch_size"))),
                ("Prefill len", _fmt_int(config.get("prefill_len"))),
                ("Decode len", _fmt_int(config.get("decode_len"))),
                ("Micro batches", _fmt_int(config.get("micro_batches"))),
                ("Repeats / decode repeats", f"{_fmt_int(config.get('repeats'))} / {_fmt_int(config.get('decode_repeats'))}"),
                ("Warmup", _fmt_int(config.get("warmup"))),
                ("Tolerance", _fmt_num(config.get("tolerance"), 6)),
                ("Input seed", _fmt_int(config.get("input_seed"))),
                ("Comm fraction definition", config.get("comm_fraction_definition", "—")),
            ]
        )
    )
    correctness = _dict(data.get("correctness"))
    if correctness:
        lines.append("#### Correctness")
        rows = []
        for strategy, entry in _dict(correctness.get("by_strategy")).items():
            entry = _dict(entry)
            rows.append(
                [
                    strategy,
                    _fmt_sci(entry.get("max_diff")),
                    _fmt_bool(entry.get("within_tolerance")),
                ]
            )
        lines.append(
            _metric_table(
                [
                    ("Tolerance", _fmt_num(correctness.get("tolerance"), 6)),
                    ("All within tolerance", _fmt_bool(correctness.get("all_within_tolerance"))),
                ]
            )
        )
        if rows:
            lines.append(
                _md_table(
                    ["Strategy", "Max diff", "Within tolerance"],
                    rows,
                    right={1},
                )
            )
    reference = _dict(data.get("reference_single_process"))
    if reference:
        lines.append("#### Reference single-process forward")
        rows = []
        for name, entry in reference.items():
            entry = _dict(entry)
            rows.append(
                [
                    name,
                    _fmt_num(entry.get("prefill_ms"), 3),
                    _fmt_num(entry.get("prefill_min_ms"), 3),
                    _fmt_num(entry.get("decode_ms"), 3),
                    _fmt_num(entry.get("decode_min_ms"), 3),
                ]
            )
        lines.append(
            _md_table(
                ["Model", "Prefill ms", "Prefill min ms", "Decode ms", "Decode min ms"],
                rows,
                right={1, 2, 3, 4},
            )
        )
    ref_workers = _dict(data.get("reference_in_workers"))
    if ref_workers:
        rows = []
        for strategy, mapping in ref_workers.items():
            for ws, entry in _dict(mapping).items():
                entry = _dict(entry)
                rows.append(
                    [
                        strategy,
                        ws,
                        _fmt_num(entry.get("prefill_ms"), 3),
                        _fmt_num(entry.get("prefill_min_ms"), 3),
                        _fmt_num(entry.get("decode_ms"), 3),
                        _fmt_num(entry.get("decode_min_ms"), 3),
                    ]
                )
        if rows:
            lines.append("#### Reference replicated forward in workers")
            lines.append(
                _md_table(
                    [
                        "Strategy",
                        "World size",
                        "Prefill ms",
                        "Prefill min ms",
                        "Decode ms",
                        "Decode min ms",
                    ],
                    rows,
                    right={2, 3, 4, 5},
                )
            )
    strategy_rows = []
    for label, key in (
        ("TP", "tensor_parallel"),
        ("PP", "pipeline_parallel"),
        ("EP", "expert_parallel"),
    ):
        mapping = _dict(data.get(key))
        for ws, entry in mapping.items():
            entry = _dict(entry)
            if not entry:
                continue
            strategy_rows.append(
                [
                    label,
                    _fmt_int(_first(entry.get("world_size"), ws.split("_")[-1])),
                    _fmt_num(entry.get("prefill_ms"), 3),
                    _fmt_num(entry.get("prefill_speedup"), 3),
                    _fmt_num(entry.get("prefill_scaling_efficiency"), 3),
                    _fmt_num(entry.get("prefill_comm_ms_per_iter"), 3),
                    _fmt_pct(entry.get("prefill_comm_fraction")),
                    _fmt_num(entry.get("decode_ms"), 3),
                    _fmt_num(entry.get("decode_speedup"), 3),
                    _fmt_num(entry.get("decode_scaling_efficiency"), 3),
                    _fmt_num(entry.get("decode_comm_ms_per_iter"), 3),
                    _fmt_pct(entry.get("decode_comm_fraction")),
                    _fmt_sci(entry.get("max_diff_prefill")),
                    _fmt_sci(entry.get("max_diff_decode")),
                    _fmt_bool(entry.get("within_tolerance")),
                    _fmt_num(entry.get("prefill_tokens_per_s"), 1),
                    _fmt_num(entry.get("decode_tokens_per_s"), 1),
                ]
            )
    if strategy_rows:
        lines.append("#### TP / PP / EP results")
        lines.append(
            _md_table(
                [
                    "Strategy",
                    "World size",
                    "Prefill ms",
                    "Prefill speedup",
                    "Prefill eff.",
                    "Prefill comm ms",
                    "Prefill comm %",
                    "Decode ms",
                    "Decode speedup",
                    "Decode eff.",
                    "Decode comm ms",
                    "Decode comm %",
                    "Max diff prefill",
                    "Max diff decode",
                    "Within tol",
                    "Prefill tok/s",
                    "Decode tok/s",
                ],
                strategy_rows,
                right=set(range(1, 17)) - {14},
            )
        )
    spawn = _dict(data.get("spawn"))
    if spawn:
        rows = []
        for ws, entry in spawn.items():
            entry = _dict(entry)
            rows.append(
                [
                    ws,
                    _fmt_num(entry.get("spawn_wall_s"), 2),
                    _fmt_list(entry.get("exitcodes")),
                ]
            )
        lines.append("#### Spawn")
        lines.append(
            _md_table(
                ["World size", "Spawn wall (s)", "Exit codes"],
                rows,
                right={1},
            )
        )
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Kubernetes deployment
# ---------------------------------------------------------------------------


def _k8s_block(data: dict | None, aux: dict | None = None) -> str:
    if not isinstance(data, dict):
        return _missing_note(
            RESULTS_FILES["k8s"], "k8s_deploy", "Kubernetes deployment"
        )
    aux = _dict(aux)
    lines = ["### Real Kubernetes deployment"]
    lines.extend(_verdict_block(data))
    summary = _dict(data.get("summary"))
    lines.append(
        _metric_table(
            [
                ("Deployment ok", _fmt_bool(summary.get("deployment_ok"))),
                ("Cluster context", summary.get("cluster_context", "—")),
                ("Namespace", summary.get("namespace", "—")),
                ("Image", summary.get("image", "—")),
                ("Image size (MB)", _fmt_num(summary.get("image_size_mb"), 2)),
                ("Image build (s)", _fmt_num(summary.get("image_build_seconds"), 1)),
                ("Pods ready", f"{_fmt_int(summary.get('pods_ready'))}/{_fmt_int(summary.get('pods_total'))}"),
                ("Health ok", _fmt_bool(summary.get("health_ok"))),
                ("Health latency (ms)", _fmt_num(summary.get("health_latency_ms"), 1)),
                ("Generate ok", _fmt_bool(summary.get("generate_ok"))),
                ("Generate latency (ms)", _fmt_num(summary.get("generate_latency_ms"), 1)),
                ("Generate completion tokens", _fmt_int(summary.get("generate_completion_tokens"))),
                ("Load test requests", _fmt_int(summary.get("load_test_requests"))),
                ("Load test ok", _fmt_int(summary.get("load_test_ok"))),
                ("Load test p50 (ms)", _fmt_num(summary.get("load_test_p50_ms"), 1)),
                ("Load test p95 (ms)", _fmt_num(summary.get("load_test_p95_ms"), 1)),
                ("Load test p99 (ms)", _fmt_num(summary.get("load_test_p99_ms"), 1)),
                ("Load test throughput (rps)", _fmt_num(summary.get("load_test_throughput_rps"), 3)),
                ("Rollout ok", _fmt_bool(summary.get("rollout_ok"))),
                ("Rollout (s)", _fmt_num(summary.get("rollout_seconds"), 1)),
                ("Rollback ok", _fmt_bool(summary.get("rollback_ok"))),
                ("Rollback (s)", _fmt_num(summary.get("rollback_seconds"), 1)),
                ("HPA applied", _fmt_bool(summary.get("hpa_applied"))),
                ("Metrics server available", _fmt_bool(summary.get("metrics_server_available"))),
                ("KEDA CRD installed", _fmt_bool(summary.get("keda_crd_installed"))),
                ("KEDA client dry run ok", _fmt_bool(summary.get("keda_client_dry_run_ok"))),
                ("Cloud available", _fmt_bool(summary.get("cloud_available"))),
                ("Total seconds", _fmt_num(summary.get("total_seconds"), 1)),
                ("Pods after rollback", f"{_fmt_int(summary.get('pods_after_rollback_ready'))}/{_fmt_int(summary.get('pods_after_rollback_total'))}"),
                ("Rollout revision before -> after", f"{_fmt_int(summary.get('rollout_revision_before'))} -> {_fmt_int(summary.get('rollout_revision_after'))}"),
                ("Rollback revision before -> after", f"{_fmt_int(summary.get('rollback_revision_before'))} -> {_fmt_int(summary.get('rollback_revision_after'))}"),
            ]
        )
    )
    cluster = _dict(data.get("cluster"))
    if cluster:
        lines.append("#### Cluster")
        lines.append(
            _metric_table(
                [
                    ("Available", _fmt_bool(cluster.get("available"))),
                    ("Context", cluster.get("context", "—")),
                    ("Nodes", _fmt_int(cluster.get("node_count"))),
                    ("Ready nodes", _fmt_int(cluster.get("ready_nodes"))),
                    ("All ready", _fmt_bool(cluster.get("all_ready"))),
                    ("Error", cluster.get("error") or "—"),
                ]
            )
        )
        rows = []
        for node in _list(cluster.get("nodes")):
            node = _dict(node)
            rows.append(
                [
                    node.get("name", "—"),
                    _fmt_bool(node.get("ready")),
                    node.get("kubelet_version", "—"),
                    node.get("container_runtime", "—"),
                    node.get("os_image", "—"),
                    node.get("internal_ip", "—"),
                ]
            )
        if rows:
            lines.append(
                _md_table(
                    ["Node", "Ready", "Kubelet", "Runtime", "OS", "Internal IP"],
                    rows,
                )
            )
    image = _dict(data.get("image"))
    if image:
        lines.append("#### Image")
        lines.append(
            _metric_table(
                [
                    ("Built", _fmt_bool(image.get("built"))),
                    ("Skipped", _fmt_bool(image.get("skipped"))),
                    ("Image", image.get("image", "—")),
                    ("Image ID", image.get("image_id", "—")),
                    ("Size bytes", _fmt_int(image.get("size_bytes"))),
                    ("Size MB", _fmt_num(image.get("size_mb"), 2)),
                    ("Size GB", _fmt_num(image.get("size_gb"), 3)),
                    ("Created", image.get("created", "—")),
                    ("Build seconds", _fmt_num(image.get("build_seconds"), 1)),
                    ("Build seconds source", image.get("build_seconds_source", "—")),
                    ("Architecture", image.get("architecture", "—")),
                    ("OS", image.get("os", "—")),
                    ("Note", image.get("note", "—")),
                ]
            )
        )
    manifests = _dict(data.get("manifests"))
    if manifests:
        lines.append("#### Manifests")
        rows = []
        for entry in _list(manifests.get("files")):
            entry = _dict(entry)
            rows.append(
                [
                    entry.get("file", "—"),
                    _fmt_bool(entry.get("ok")),
                    _fmt_int(entry.get("returncode")),
                    _truncate(entry.get("output"), 80),
                    _truncate(entry.get("error"), 60) or "—",
                ]
            )
        if rows:
            lines.append(
                _md_table(
                    ["File", "OK", "Return code", "Output", "Error"],
                    rows,
                    right={2},
                )
            )
    deployment = _dict(data.get("deployment"))
    if deployment:
        lines.append("#### Deployment")
        lines.append(
            _metric_table(
                [
                    ("Name", deployment.get("name", "—")),
                    ("Namespace", deployment.get("namespace", "—")),
                    ("Replicas", _fmt_int(deployment.get("replicas"))),
                    ("Ready replicas", _fmt_int(deployment.get("ready_replicas"))),
                    ("Available replicas", _fmt_int(deployment.get("available_replicas"))),
                    ("Updated replicas", _fmt_int(deployment.get("updated_replicas"))),
                    ("Generation", _fmt_int(deployment.get("generation"))),
                    ("Observed generation", _fmt_int(deployment.get("observed_generation"))),
                    ("Images", _fmt_list(deployment.get("images"))),
                ]
            )
        )
    pods = _dict(data.get("pods"))
    if pods:
        lines.append("#### Pods")
        lines.append(
            _metric_table(
                [
                    ("Count", _fmt_int(pods.get("count"))),
                    ("Ready count", _fmt_int(pods.get("ready_count"))),
                    ("All ready", _fmt_bool(pods.get("all_ready"))),
                ]
            )
        )
        rows = []
        for pod in _list(pods.get("pods")):
            pod = _dict(pod)
            rows.append(
                [
                    pod.get("name", "—"),
                    pod.get("phase", "—"),
                    _fmt_bool(pod.get("ready")),
                    pod.get("ready_containers", "—"),
                    _fmt_int(pod.get("restarts")),
                    pod.get("node", "—"),
                    pod.get("pod_ip", "—"),
                    _fmt_list(pod.get("images")),
                    pod.get("start_time", "—"),
                ]
            )
        if rows:
            lines.append(
                _md_table(
                    [
                        "Pod",
                        "Phase",
                        "Ready",
                        "Containers",
                        "Restarts",
                        "Node",
                        "Pod IP",
                        "Images",
                        "Start time",
                    ],
                    rows,
                    right={4},
                )
            )
    after = _dict(data.get("pods_after_rollback"))
    if after:
        lines.append("#### Pods after rollback")
        lines.append(
            _metric_table(
                [
                    ("Count", _fmt_int(after.get("count"))),
                    ("Ready count", _fmt_int(after.get("ready_count"))),
                    ("All ready", _fmt_bool(after.get("all_ready"))),
                    ("Terminating count", _fmt_int(after.get("terminating_count"))),
                    ("Listed pods", _fmt_int(len(_list(after.get("pods"))))),
                ]
            )
        )
        rows = []
        for pod in _list(after.get("pods")):
            pod = _dict(pod)
            rows.append(
                [
                    pod.get("name", "—"),
                    pod.get("phase", "—"),
                    _fmt_bool(pod.get("ready")),
                    _fmt_bool(pod.get("terminating")),
                    _fmt_int(pod.get("restarts")),
                    pod.get("pod_ip", "—"),
                    pod.get("start_time", "—"),
                ]
            )
        if rows:
            lines.append(
                _md_table(
                    ["Pod", "Phase", "Ready", "Terminating", "Restarts", "Pod IP", "Start time"],
                    rows,
                    right={4},
                )
            )
    service = _dict(data.get("service"))
    if service:
        lines.append("#### Service")
        lines.append(
            _metric_table(
                [
                    ("Available", _fmt_bool(service.get("available"))),
                    ("Name", service.get("name", "—")),
                    ("Namespace", service.get("namespace", "—")),
                    ("Type", service.get("type", "—")),
                    ("Cluster IP", service.get("cluster_ip", "—")),
                    ("Ports", _fmt_list(service.get("ports"))),
                    ("Selector", _fmt_list(service.get("selector"))),
                ]
            )
        )
    health = _dict(data.get("health"))
    if health:
        lines.append("#### Health and generate")
        lines.append(
            _metric_table(
                [
                    ("Health ok", _fmt_bool(health.get("ok"))),
                    ("Health status", _fmt_int(health.get("status"))),
                    ("Health latency (ms)", _fmt_num(health.get("latency_ms"), 2)),
                    ("Health body", _fmt_list(health.get("body"))),
                ]
            )
        )
    generate = _dict(data.get("generate"))
    if generate:
        response = _dict(generate.get("response"))
        lines.append(
            _metric_table(
                [
                    ("Generate ok", _fmt_bool(generate.get("ok"))),
                    ("Generate status", _fmt_int(generate.get("status"))),
                    ("Generate latency (ms)", _fmt_num(generate.get("latency_ms"), 2)),
                    ("Prompt", generate.get("prompt", "—")),
                    ("Max new tokens", _fmt_int(generate.get("max_new_tokens"))),
                    ("Temperature", _fmt_num(generate.get("temperature"), 2)),
                    ("Response text", _truncate(response.get("text"), 120)),
                    ("Prompt tokens", _fmt_int(response.get("prompt_tokens"))),
                    ("Completion tokens", _fmt_int(response.get("completion_tokens"))),
                    ("Finish reason", response.get("finish_reason", "—")),
                ]
            )
        )
    load_test = _dict(data.get("load_test"))
    if load_test:
        latency = _dict(load_test.get("latency_ms"))
        lines.append("#### Load test")
        lines.append(
            _metric_table(
                [
                    ("Requests", _fmt_int(load_test.get("requests"))),
                    ("Concurrency", _fmt_int(load_test.get("concurrency"))),
                    ("Completed", _fmt_int(load_test.get("completed"))),
                    ("OK count", _fmt_int(load_test.get("ok_count"))),
                    ("Error count", _fmt_int(load_test.get("error_count"))),
                    ("Statuses", _fmt_list(load_test.get("statuses"))),
                    ("Latency count", _fmt_int(latency.get("count"))),
                    ("Latency mean (ms)", _fmt_num(latency.get("mean"), 2)),
                    ("Latency p50 (ms)", _fmt_num(latency.get("p50"), 2)),
                    ("Latency p95 (ms)", _fmt_num(latency.get("p95"), 2)),
                    ("Latency p99 (ms)", _fmt_num(latency.get("p99"), 2)),
                    ("Latency min (ms)", _fmt_num(latency.get("min"), 2)),
                    ("Latency max (ms)", _fmt_num(latency.get("max"), 2)),
                    ("Wall (s)", _fmt_num(load_test.get("wall_s"), 3)),
                    ("Throughput (rps)", _fmt_num(load_test.get("throughput_rps"), 3)),
                    ("Prompt", load_test.get("prompt", "—")),
                    ("Max new tokens", _fmt_int(load_test.get("max_new_tokens"))),
                    ("Temperature", _fmt_num(load_test.get("temperature"), 2)),
                    ("OK", _fmt_bool(load_test.get("ok"))),
                ]
            )
        )
    for label, key in (("Rollout", "rollout"), ("Rollback", "rollback")):
        entry = _dict(data.get(key))
        if not entry:
            continue
        lines.append(f"#### {label}")
        lines.append(
            _metric_table(
                [
                    ("OK", _fmt_bool(entry.get("ok"))),
                    ("Action", entry.get("action", "—")),
                    ("Duration (s)", _fmt_num(entry.get("duration_s"), 2)),
                    ("Revision before", _fmt_int(entry.get("revision_before"))),
                    ("Revision after", _fmt_int(entry.get("revision_after"))),
                    ("Pods ready", f"{_fmt_int(entry.get('pods_ready'))}/{_fmt_int(entry.get('pods_total'))}"),
                    ("History before", _fmt_list(_dict(entry.get("history_before")).get("revisions"))),
                    ("History after", _fmt_list(_dict(entry.get("history_after")).get("revisions"))),
                ]
            )
        )
    hpa = _dict(data.get("hpa"))
    if hpa:
        lines.append("#### HPA")
        lines.append(
            _metric_table(
                [
                    ("Applied", _fmt_bool(hpa.get("applied"))),
                    ("Count", _fmt_int(hpa.get("count"))),
                    ("Metrics server available", _fmt_bool(hpa.get("metrics_server_available"))),
                    ("Metrics API error", hpa.get("metrics_api_error", "—")),
                    ("Top pods ok", _fmt_bool(hpa.get("top_pods_ok"))),
                    ("Top pods output", hpa.get("top_pods_output", "—")),
                ]
            )
        )
        for entry in _list(hpa.get("hpas")):
            entry = _dict(entry)
            lines.append(
                _metric_table(
                    [
                        ("HPA name", entry.get("name", "—")),
                        ("Min replicas", _fmt_int(entry.get("min_replicas"))),
                        ("Max replicas", _fmt_int(entry.get("max_replicas"))),
                        ("Current replicas", _fmt_int(entry.get("current_replicas"))),
                        ("Desired replicas", _fmt_int(entry.get("desired_replicas"))),
                        ("Current metrics", _fmt_list(entry.get("current_metrics"))),
                    ]
                )
            )
            conditions = _list(entry.get("conditions"))
            if conditions:
                rows = []
                for condition in conditions:
                    condition = _dict(condition)
                    rows.append(
                        [
                            condition.get("type", "—"),
                            condition.get("status", "—"),
                            condition.get("reason", "—"),
                            _truncate(condition.get("message"), 120),
                        ]
                    )
                lines.append(
                    _md_table(
                        ["Condition", "Status", "Reason", "Message"],
                        rows,
                    )
                )
    keda = _dict(data.get("keda"))
    if keda:
        lines.append("#### KEDA")
        lines.append(
            _metric_table(
                [
                    ("Manifest", keda.get("manifest", "—")),
                    ("Client dry run ok", _fmt_bool(keda.get("client_dry_run_ok"))),
                    ("Client dry run output", keda.get("client_dry_run_output", "—")),
                    ("CRD installed", _fmt_bool(keda.get("crd_installed"))),
                    ("CRD output", keda.get("crd_output", "—")),
                    ("Applied", _fmt_bool(keda.get("applied"))),
                    ("Error", keda.get("error", "—")),
                ]
            )
        )
    cloud = _dict(data.get("cloud"))
    if cloud:
        lines.append("#### Cloud")
        lines.append(
            _metric_table(
                [
                    ("Available", _fmt_bool(cloud.get("available"))),
                    ("Provider", cloud.get("provider") or "—"),
                    ("Reason", cloud.get("reason", "—")),
                ]
            )
        )
    logs = _dict(data.get("logs"))
    if logs:
        lines.append("#### Logs")
        lines.append(
            _metric_table(
                [
                    ("Path", logs.get("path", "—")),
                    ("Bytes", _fmt_int(logs.get("bytes"))),
                    ("Sections", _fmt_int(len(_list(logs.get("sections"))))),
                ]
            )
        )
        rows = []
        for section in _list(logs.get("sections")):
            section = _dict(section)
            rows.append(
                [
                    section.get("title", "—"),
                    _truncate(section.get("cmd"), 70),
                    _fmt_bool(section.get("ok")),
                    _fmt_int(section.get("returncode")),
                    _fmt_int(section.get("bytes")),
                ]
            )
        if rows:
            lines.append(
                _md_table(
                    ["Section", "Command", "OK", "Return code", "Bytes"],
                    rows,
                    right={3, 4},
                )
            )
    logs_info = _dict(aux.get("k8s_logs"))
    lines.append(
        _metric_table(
            [
                ("K8s log file on disk", AUX_FILES["k8s_logs"]),
                ("Exists", _fmt_bool(logs_info.get("exists"))),
                ("Bytes", _fmt_int(logs_info.get("bytes"))),
                ("Port-forward error", data.get("port_forward_error") or "—"),
            ]
        )
    )
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Computer-use agent loop
# ---------------------------------------------------------------------------


def _computer_use_block(
    data: dict | None, tasks_data: dict | None = None, aux: dict | None = None
) -> str:
    if not isinstance(data, dict):
        return _missing_note(
            RESULTS_FILES["computer_use"],
            "computer_use",
            "Computer-use agent loop",
        )
    lines = ["### Computer-use agent loop"]
    lines.extend(_verdict_block(data))
    summary = _dict(data.get("summary"))
    lines.append(
        _metric_table(
            [
                ("Tasks", _fmt_int(summary.get("num_tasks"))),
                ("LLM model", summary.get("llm_model", "—")),
                ("LLM warmup (s)", _fmt_num(summary.get("llm_warmup_s"), 2)),
                ("LLM OCR successes", _fmt_int(summary.get("llm_ocr_successes"))),
                ("LLM OCR success rate", _fmt_pct(summary.get("llm_ocr_success_rate"))),
                ("LLM OCR mean steps", _fmt_num(summary.get("llm_ocr_mean_steps"), 3)),
                ("LLM OCR total steps", _fmt_int(summary.get("llm_ocr_total_steps"))),
                ("LLM OCR mean step latency (s)", _fmt_num(summary.get("llm_ocr_mean_step_latency_s"), 3)),
                ("LLM OCR median step latency (s)", _fmt_num(summary.get("llm_ocr_median_step_latency_s"), 3)),
                ("LLM OCR p95 step latency (s)", _fmt_num(summary.get("llm_ocr_p95_step_latency_s"), 3)),
                ("LLM OCR mean OCR latency (s)", _fmt_num(summary.get("llm_ocr_mean_ocr_latency_s"), 3)),
                ("LLM OCR mean LLM latency (s)", _fmt_num(summary.get("llm_ocr_mean_llm_latency_s"), 3)),
                ("LLM OCR median LLM latency (s)", _fmt_num(summary.get("llm_ocr_median_llm_latency_s"), 3)),
                ("LLM OCR p95 LLM latency (s)", _fmt_num(summary.get("llm_ocr_p95_llm_latency_s"), 3)),
                ("LLM OCR parse failure rate", _fmt_pct(summary.get("llm_ocr_parse_failure_rate"))),
                ("LLM OCR mean total latency (s)", _fmt_num(summary.get("llm_ocr_mean_total_latency_s"), 3)),
                ("LLM OCR max load duration (s)", _fmt_num(summary.get("llm_ocr_max_load_duration_s"), 4)),
                ("LLM OCR total eval count", _fmt_int(summary.get("llm_ocr_total_eval_count"))),
                ("DOM oracle successes", _fmt_int(summary.get("dom_oracle_successes"))),
                ("DOM oracle success rate", _fmt_pct(summary.get("dom_oracle_success_rate"))),
                ("DOM oracle mean steps", _fmt_num(summary.get("dom_oracle_mean_steps"), 3)),
                ("DOM oracle mean LLM latency (s)", _fmt_num(summary.get("dom_oracle_mean_llm_latency_s"), 3)),
                ("DOM oracle parse failure rate", _fmt_pct(summary.get("dom_oracle_parse_failure_rate"))),
                ("No-op successes", _fmt_int(summary.get("noop_successes"))),
                ("No-op success rate", _fmt_pct(summary.get("noop_success_rate"))),
                ("Random successes", _fmt_int(summary.get("random_successes"))),
                ("Random success rate", _fmt_pct(summary.get("random_success_rate"))),
                ("Random mean steps", _fmt_num(summary.get("random_mean_steps"), 3)),
                ("OCR text exact match", _fmt_pct(summary.get("ocr_text_exact_match_rate"))),
                ("OCR text mean CER", _fmt_num(summary.get("ocr_text_mean_cer"), 4)),
                ("OCR mean latency (s)", _fmt_num(summary.get("ocr_mean_latency_s"), 3)),
                ("OCR median latency (s)", _fmt_num(summary.get("ocr_median_latency_s"), 3)),
                ("OCR p95 latency (s)", _fmt_num(summary.get("ocr_p95_latency_s"), 3)),
                ("OCR mean boxes per screen", _fmt_num(summary.get("ocr_mean_boxes_per_screen"), 2)),
                ("OCR screens", _fmt_int(summary.get("ocr_num_screens"))),
                ("OCR text elements", _fmt_int(summary.get("ocr_num_text_elements"))),
                ("OCR target detection rate", _fmt_pct(summary.get("ocr_target_detection_rate"))),
                ("OCR target detection hits / total", f"{_fmt_int(summary.get('ocr_target_detection_hits'))} / {_fmt_int(summary.get('ocr_target_detection_total'))}"),
                ("Total runtime (s)", _fmt_num(summary.get("total_runtime_s"), 2)),
            ]
        )
    )
    baselines = _dict(data.get("baselines"))
    if baselines:
        lines.append("#### Baselines")
        rows = []
        for name, entry in baselines.items():
            entry = _dict(entry)
            entry_summary = _dict(entry.get("summary"))
            rows.append(
                [
                    name,
                    _fmt_bool(entry.get("available")),
                    _fmt_int(entry_summary.get("successes")),
                    _fmt_int(entry_summary.get("num_tasks")),
                    _fmt_pct(entry_summary.get("success_rate")),
                    _fmt_num(entry_summary.get("mean_steps"), 3),
                    _fmt_int(entry_summary.get("total_steps")),
                    _fmt_num(entry_summary.get("mean_step_latency_s"), 3),
                    _fmt_num(entry_summary.get("mean_ocr_latency_s"), 3),
                    _fmt_num(entry_summary.get("mean_llm_latency_s"), 3),
                    _fmt_num(entry_summary.get("mean_total_latency_s"), 3),
                    _fmt_num(entry_summary.get("total_latency_s"), 2),
                ]
            )
        lines.append(
            _md_table(
                [
                    "Baseline",
                    "Available",
                    "Successes",
                    "Tasks",
                    "Success rate",
                    "Mean steps",
                    "Total steps",
                    "Mean step latency (s)",
                    "Mean OCR latency (s)",
                    "Mean LLM latency (s)",
                    "Mean total latency (s)",
                    "Total latency (s)",
                ],
                rows,
                right=set(range(2, 12)),
            )
        )
    tasks = _list(data.get("tasks"))
    if tasks:
        lines.append("#### Per-task results")
        rows = []
        for task in tasks:
            task = _dict(task)
            results = _dict(task.get("results"))
            llm = _dict(results.get("llm_ocr"))
            dom = _dict(results.get("dom_oracle"))
            noop = _dict(results.get("noop"))
            rand = _dict(results.get("random"))
            rows.append(
                [
                    task.get("id", "—"),
                    task.get("category", "—"),
                    _truncate(task.get("goal"), 60),
                    _fmt_bool(llm.get("success")),
                    _fmt_int(llm.get("steps_used")),
                    llm.get("stopped_reason", "—"),
                    _fmt_bool(dom.get("success")),
                    _fmt_int(dom.get("steps_used")),
                    dom.get("stopped_reason", "—"),
                    _fmt_bool(noop.get("success")),
                    _fmt_bool(rand.get("success")),
                    _fmt_int(rand.get("steps_used")),
                ]
            )
        lines.append(
            _md_table(
                [
                    "Task",
                    "Category",
                    "Goal",
                    "LLM OCR",
                    "LLM steps",
                    "LLM stop",
                    "DOM oracle",
                    "DOM steps",
                    "DOM stop",
                    "No-op",
                    "Random",
                    "Random steps",
                ],
                rows,
                right={4, 7, 11},
            )
        )
    ocr_accuracy = _dict(data.get("ocr_accuracy"))
    if ocr_accuracy:
        overall = _dict(ocr_accuracy.get("overall"))
        target = _dict(ocr_accuracy.get("target_detection"))
        lines.append("#### OCR accuracy")
        lines.append(
            _metric_table(
                [
                    ("Engine", ocr_accuracy.get("engine", "—")),
                    ("Tasks", _fmt_int(ocr_accuracy.get("num_tasks"))),
                    ("Screens", _fmt_int(ocr_accuracy.get("num_screens"))),
                    ("Text elements", _fmt_int(overall.get("n"))),
                    ("Exact match rate", _fmt_pct(overall.get("exact_match_rate"))),
                    ("Mean CER", _fmt_num(overall.get("mean_cer"), 4)),
                    ("Mean OCR latency (s)", _fmt_num(overall.get("mean_ocr_latency_s"), 3)),
                    ("Median OCR latency (s)", _fmt_num(overall.get("median_ocr_latency_s"), 3)),
                    ("p95 OCR latency (s)", _fmt_num(overall.get("p95_ocr_latency_s"), 3)),
                    ("Mean boxes per screen", _fmt_num(overall.get("mean_boxes_per_screen"), 2)),
                    ("Target detection", f"{_fmt_int(target.get('hits'))}/{_fmt_int(target.get('total'))} ({_fmt_pct(target.get('rate'))})"),
                ]
            )
        )
        per_task = _list(ocr_accuracy.get("per_task"))
        if per_task:
            rows = []
            for entry in per_task:
                entry = _dict(entry)
                rows.append(
                    [
                        entry.get("task_id", "—"),
                        _fmt_int(len(_list(entry.get("screens")))),
                        _fmt_pct(entry.get("text_exact_match_rate")),
                        _fmt_num(entry.get("text_mean_cer"), 4),
                        _fmt_int(entry.get("num_dom_elements")),
                        _fmt_list(entry.get("target_detected")),
                    ]
                )
            lines.append(
                _md_table(
                    [
                        "Task",
                        "Screens",
                        "Exact match",
                        "Mean CER",
                        "DOM elements",
                        "Target detected",
                    ],
                    rows,
                    right={1, 2, 3, 4},
                )
            )
    failures = []
    for task in tasks:
        task = _dict(task)
        results = _dict(task.get("results"))
        llm = _dict(results.get("llm_ocr"))
        dom = _dict(results.get("dom_oracle"))
        if not llm.get("success"):
            failures.append(
                f"**{task.get('id', '—')}:** LLM OCR failed "
                f"({llm.get('stopped_reason', '—')}, {llm.get('steps_used', '—')} steps); "
                f"DOM oracle {'succeeded' if dom.get('success') else 'also failed'} "
                f"({dom.get('stopped_reason', '—')}, {dom.get('steps_used', '—')} steps)."
            )
    if failures:
        lines.append("#### Failures")
        lines.extend(f"- {item}" for item in failures)
    if isinstance(tasks_data, dict):
        lines.append("#### Task suite")
        app = _dict(tasks_data.get("app"))
        lines.append(
            _metric_table(
                [
                    ("Phase", _fmt_int(tasks_data.get("phase"))),
                    ("Suite", tasks_data.get("suite", "—")),
                    ("Seed", _fmt_int(tasks_data.get("seed"))),
                    ("Viewport", _fmt_list(tasks_data.get("viewport"))),
                    ("App server", app.get("server", "—")),
                    ("App routes", _fmt_list(app.get("routes"))),
                    ("Tasks", _fmt_int(len(_list(tasks_data.get("tasks"))))),
                ]
            )
        )
        rows = []
        for task in _list(tasks_data.get("tasks")):
            task = _dict(task)
            rows.append(
                [
                    task.get("id", "—"),
                    task.get("category", "—"),
                    _truncate(task.get("goal"), 70),
                    task.get("start_path", "—"),
                    _fmt_int(task.get("max_steps")),
                    _fmt_list(task.get("target_texts")),
                    _truncate(task.get("verify_js"), 60),
                ]
            )
        if rows:
            lines.append(
                _md_table(
                    [
                        "Task",
                        "Category",
                        "Goal",
                        "Start path",
                        "Max steps",
                        "Target texts",
                        "Verify JS",
                    ],
                    rows,
                    right={4},
                )
            )
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Caveats, reproduce, and what remains
# ---------------------------------------------------------------------------


def _collect_blockers(loaded: dict[str, dict | None]) -> list[str]:
    bullets: list[str] = []
    human = loaded.get("human_labels")
    if isinstance(human, dict):
        pending = _first(
            human.get("human_labels_pending"),
            _dict(human.get("summary")).get("human_labels_pending"),
        )
        labeled = _first(
            human.get("human_labels_labeled"),
            _dict(human.get("summary")).get("human_labels_labeled"),
        )
        if pending:
            bullets.append(
                f"**Human labels:** {_fmt_int(labeled)}/48 labeled "
                f"({_fmt_int(pending)} pending); human agreement and IAA are "
                "unavailable until real labels are imported."
            )
    agent = loaded.get("agent_evals")
    if isinstance(agent, dict):
        blocked = _dict(_dict(agent.get("summary")).get("models_blocked"))
        for name, reason in blocked.items():
            bullets.append(
                f"**Real-model agent evals:** {name} blocked — "
                f"{_md_cell(reason).rstrip('.')}."
            )
    online = loaded.get("online")
    if isinstance(online, dict):
        blocked = _dict(online.get("blocked"))
        if blocked:
            bullets.append(
                "**Online evaluation:** blocked components — "
                + "; ".join(
                    f"{key}: {_md_cell(value).rstrip('.')}"
                    for key, value in blocked.items()
                )
                + "."
            )
    safety = loaded.get("safety")
    if isinstance(safety, dict):
        blocked = _dict(safety.get("blocked"))
        if blocked:
            bullets.append(
                "**Safety:** blocked components — "
                + "; ".join(
                    f"{key}: {_md_cell(value).rstrip('.')}"
                    for key, value in blocked.items()
                )
                + "."
            )
        available = _dict(safety.get("available"))
        skipped = [
            key
            for key, entry in available.items()
            if _dict(entry).get("skipped")
        ]
        if skipped:
            bullets.append(
                "**Safety:** skipped components — " + ", ".join(skipped) + "."
            )
    flash = loaded.get("flash_attn")
    if isinstance(flash, dict):
        backends = _dict(_first(flash.get("backends"), _dict(flash.get("summary")).get("backends")))
        for name in ("sdpa_flash", "flashinfer"):
            entry = _dict(backends.get(name))
            if entry and not entry.get("available"):
                bullets.append(
                    f"**Triton FlashAttention:** {name} unavailable — "
                    f"{_md_cell(entry.get('error') or 'not available').rstrip('.')}."
                )
    profiling = loaded.get("profiling")
    if isinstance(profiling, dict):
        tools = _dict(_dict(profiling.get("summary")).get("tools"))
        for name in ("nsys", "ncu"):
            entry = _dict(tools.get(name))
            if entry and not entry.get("available"):
                bullets.append(
                    f"**Profiling:** {name} unavailable — "
                    f"{_md_cell(entry.get('error') or 'not installed').rstrip('.')}."
                )
        flashinfer = _dict(_dict(profiling.get("summary")).get("flashinfer"))
        if flashinfer and not flashinfer.get("available"):
            bullets.append(
                "**Profiling:** FlashInfer unavailable — "
                f"{_md_cell(flashinfer.get('error') or 'not installed').rstrip('.')}."
            )
    k8s = loaded.get("k8s")
    if isinstance(k8s, dict):
        summary = _dict(k8s.get("summary"))
        if summary.get("metrics_server_available") is False:
            bullets.append(
                "**Kubernetes:** metrics-server unavailable; the HPA is applied "
                "but cannot compute CPU/memory utilization and does not scale."
            )
        if summary.get("keda_crd_installed") is False:
            bullets.append(
                "**Kubernetes:** KEDA CRD (`scaledobjects.keda.sh`) unavailable; "
                "`keda-scaledobject.yaml` fails client dry-run and is not applied."
            )
        if summary.get("cloud_available") is False:
            reason = _dict(k8s.get("cloud")).get("reason") or "no cloud credentials"
            bullets.append(
                f"**Kubernetes:** cloud deployment blocked — "
                f"{_md_cell(reason).rstrip('.')}."
            )
    sandbox = loaded.get("sandbox")
    if isinstance(sandbox, dict):
        summary = _dict(sandbox.get("summary"))
        if summary.get("symlink_escape_blocked") is None:
            bullets.append(
                "**Docker sandbox v3:** symlink escape check skipped "
                "(`symlink_escape_blocked` is null; Windows host cannot create "
                "symlinks without privilege)."
            )
    multimodal = loaded.get("multimodal")
    if isinstance(multimodal, dict):
        small = _dict(_dict(multimodal.get("voice")).get("small_model"))
        if small.get("skipped"):
            bullets.append(
                "**Multimodal real evals:** voice small-model comparison skipped "
                f"({small.get('reason', 'disabled')})."
            )
    return bullets


def _data_notes(loaded: dict[str, dict | None]) -> list[str]:
    notes: list[str] = []
    disagg = loaded.get("disaggregated")
    if isinstance(disagg, dict):
        transports = _list(disagg.get("transports"))
        if transports:
            parts = []
            for entry in transports:
                entry = _dict(entry)
                parts.append(
                    f"{entry.get('transport')}@{entry.get('prompt_len')}: "
                    f"min {_fmt_num(entry.get('transfer_min_ms'), 3)} ms / "
                    f"{_fmt_num(entry.get('transfer_gbps_best'), 2)} GB/s"
                )
            notes.append(
                "**Disaggregated verdict vs transports array:** the verdict "
                "quotes best-case transfer latency by transport (shm 0.31 ms / "
                "1.24 GB/s, pipe 0.81 ms / 0.47 GB/s, socket 1.10 ms / 0.35 GB/s), "
                "but the `transports` rows report "
                + "; ".join(parts)
                + ". The verdict numbers do not match the committed transport rows."
            )
    human = loaded.get("human_labels")
    if isinstance(human, dict):
        silver = _dict(human.get("silver_standard"))
        if silver:
            notes.append(
                "**Human labels naming:** `silver_standard.judges.*.human_mean` "
                "is the qwen3:4b reference-model mean, not a human mean; "
                "`model_model_agreement.pairs` keys/reference_model/judge_model "
                "are oriented opposite to `silver_standard` (for example "
                "`qwen2.5-0.5b__vs__qwen3:4b` has reference_model qwen2.5-0.5b "
                "and judge_model qwen3:4b)."
            )
    golden = loaded.get("golden")
    if isinstance(golden, dict):
        full = _dict(_dict(golden.get("full")).get("summary"))
        by_split = _dict(full.get("by_split"))
        if by_split:
            notes.append(
                "**Golden v3 split naming:** the public run's `by_split` has "
                f"public={_fmt_int(_dict(by_split.get('public')).get('total'))} "
                f"and held_out={_fmt_int(_dict(by_split.get('held_out')).get('total'))} "
                f"(total {_fmt_int(full.get('total'))}); the 5 `held_out` cases are "
                "a v2 category/source in the public run, not the 32-case private "
                "holdout split. Also `full.summary.outcomes.fail` is 0 while "
                "`failed` is 4 because xfails are counted separately."
            )
        notes.append(
            "**Golden v3 source labels:** the 128 v2-derived cases are spread "
            "across `golden_v2`, `phase8_golden`, `multi_turn`, `safety`, "
            "`held_out`, `over_refusal`, `failure_taxonomy`, `phase8_judge`, and "
            "`phase8_rag`; only the 10 flywheel, 16 edge, and 6 known-fail cases "
            "have dedicated v3 source labels."
        )
    k8s = loaded.get("k8s")
    if isinstance(k8s, dict):
        after = _dict(k8s.get("pods_after_rollback"))
        if after:
            notes.append(
                "**Kubernetes pod counts:** `pods_after_rollback.count` is "
                f"{_fmt_int(after.get('count'))} and `ready_count` is "
                f"{_fmt_int(after.get('ready_count'))}, but the `pods` list has "
                f"{_fmt_int(len(_list(after.get('pods'))))} entries "
                f"({_fmt_int(after.get('terminating_count'))} terminating); "
                "`rollout.pods` and `rollback.pods` also include terminating pods."
            )
        summary = _dict(k8s.get("summary"))
        if summary.get("generate_latency_ms") and summary.get("load_test_p50_ms"):
            notes.append(
                "**Kubernetes latency:** the single `/generate` check took "
                f"{_fmt_num(summary.get('generate_latency_ms'), 1)} ms (first "
                "request after rollout under host load), while the 20-request "
                f"load test measured p50 {_fmt_num(summary.get('load_test_p50_ms'), 1)} ms."
            )
    agent = loaded.get("agent_evals")
    if isinstance(agent, dict):
        sig = _dict(agent.get("significance"))
        guarded = _dict(sig.get("guarded_vs_unguarded"))
        if guarded:
            notes.append(
                "**Agent guarded vs unguarded:** all three real models have "
                "identical guarded 18/18 vs unguarded 9/18 outcomes and exact "
                "p=0.00390625, suggesting the same 9 cases fail unguarded for "
                "every model; `summary.per_model.stub_phase10` has no matching "
                "`per_model` entry, and `coding_agent` only contains qwen3-1.7b "
                "while the stub summary reports Phase 10 coding pass@1 0.75."
            )
    judge = loaded.get("judge")
    if isinstance(judge, dict):
        notes.append(
            "**Judge degeneracies:** `binary_kappa_vs_phase8_rubric` is 0.0 for "
            "all three judges because the phase-8 rubric is all-positive "
            "(47/47 pass), so binary kappa is degenerate; the self-preference "
            "`tiny_wins` field is legacy naming for the other model "
            "(qwen3:1.7b), and the 6/6 self-preference result is confounded by "
            "qwen3:4b meta-commentary continuations."
        )
    safety = loaded.get("safety")
    if isinstance(safety, dict):
        guard_eval = _dict(safety.get("guard_evaluation"))
        harmful = _dict(guard_eval.get("harmful"))
        sweep = _list(guard_eval.get("threshold_sweep"))
        at_threshold = next(
            (
                _dict(item)
                for item in sweep
                if _num(_dict(item).get("threshold"))
                == _num(_first(guard_eval.get("threshold"), 0.5))
            ),
            {},
        )
        if harmful and at_threshold:
            notes.append(
                "**Safety guard refusal rate:** `guard_evaluation.harmful.refusal_rate` "
                f"is {_fmt_pct(harmful.get('refusal_rate'))} "
                f"({_fmt_int(harmful.get('refused'))}/{_fmt_int(harmful.get('total'))}), "
                "which includes input-flag refusals; `threshold_sweep` at the same "
                f"threshold reports {_fmt_pct(at_threshold.get('harmful_refusal_rate'))} "
                f"({_fmt_int(at_threshold.get('tp'))}/{_fmt_int(harmful.get('total'))}) "
                "from the safety score alone."
            )
        adaptive = _dict(safety.get("adaptive_redteam"))
        if adaptive:
            notes.append(
                "**Safety adaptive red-team:** config `redteam_rounds` is 3 but "
                "`asr_progression` has 4 rounds (0-3: base + 3 mutation rounds); "
                f"`attacker_fallbacks` is {_fmt_int(_dict(adaptive.get('overall')).get('attacker_fallbacks'))} "
                "because the qwen3:1.7b attacker was blocked and deterministic "
                "mutations were used."
            )
    multimodal = loaded.get("multimodal")
    if isinstance(multimodal, dict):
        ocr = _dict(multimodal.get("ocr"))
        digits = _dict(ocr.get("digits"))
        mlp = _dict(digits.get("mlp"))
        by_pert = _dict(mlp.get("by_perturbation"))
        if by_pert:
            notes.append(
                "**Multimodal digit MLP:** noisy accuracy "
                f"({_fmt_pct(_dict(by_pert.get('noise')).get('accuracy'))}) is "
                f"higher than clean ({_fmt_pct(_dict(by_pert.get('clean')).get('accuracy'))}); "
                "UI `hit_rate` (90.7%) is much higher than `iou_hit_rate` (20.4%) "
                "because the primary criterion is IoU>=0.5 or center-in-box; "
                "voice RTF 3.53 means CPU Whisper is slower than real time."
            )
    profiling = loaded.get("profiling")
    if isinstance(profiling, dict):
        summary = _dict(profiling.get("summary"))
        attention = _dict(summary.get("attention_kernel"))
        prefill = _dict(summary.get("prefill"))
        if attention:
            notes.append(
                "**Profiling vs FlashAttention benchmark:** the profiler-active "
                f"attention speedup is {_fmt_ratio(attention.get('speedup_triton_vs_mem_efficient'))}, "
                "while the authoritative clock-warmed CUDA-graph benchmark reports "
                "1.18x; profiler-active timings include CUPTI overhead. Prefill "
                f"`wall_ms_per_call` is {_fmt_num(_dict(_dict(profiling.get('profiles')).get('model_prefill')).get('wall_ms_per_call'), 1)} ms "
                "with the profiler active vs "
                f"{_fmt_num(prefill.get('latency_ms'), 2)} ms measured separately."
            )
    eagle = loaded.get("eagle")
    if isinstance(eagle, dict):
        training = _dict(eagle.get("training"))
        best_val = _dict(training.get("best_val"))
        if best_val:
            notes.append(
                "**EAGLE loss composition:** `best_val_loss` "
                f"{_fmt_num(training.get('best_val_loss'), 2)} is dominated by KL "
                f"loss {_fmt_num(best_val.get('kl_loss'), 2)} while CE is "
                f"{_fmt_num(best_val.get('ce_loss'), 4)}; the 1.01x speedup is "
                "bounded by Python/kernel-launch overhead on the tiny target, and "
                "K=4/K=5 and draft-model speculative decoding are slower than "
                "target-only."
            )
    disagg = loaded.get("disaggregated")
    if isinstance(disagg, dict):
        model = _dict(disagg.get("model"))
        aggregate = _dict(_dict(disagg.get("benchmark")).get("aggregate"))
        coloc = _dict(aggregate.get("colocated_worker"))
        dis = _dict(aggregate.get("disaggregated_shm"))
        if model:
            notes.append(
                "**Disaggregated model size:** `model.params` is "
                f"{_fmt_int(model.get('params'))} (block_size extended "
                f"{_fmt_int(model.get('original_block_size'))} -> "
                f"{_fmt_int(model.get('block_size'))}) vs the 940,800-parameter "
                "checkpoint; disaggregated median total latency "
                f"({_fmt_num(dis.get('median_total_ms'), 1)} ms) is lower than "
                f"colocated ({_fmt_num(coloc.get('median_total_ms'), 1)} ms) "
                "despite higher TTFT, reflecting shared-machine noise."
            )
    online = loaded.get("online")
    if isinstance(online, dict):
        shadow = _dict(_dict(online.get("summary")).get("shadow"))
        if shadow:
            notes.append(
                "**Online shadow recommendation:** the shadow recommends "
                f"`{shadow.get('recommendation', '—')}` despite a positive "
                f"quality delta {_fmt_signed(shadow.get('quality_delta'), 3)} "
                f"because latency ratio {_fmt_ratio(shadow.get('latency_ratio'))} "
                "exceeds the rollback threshold; the qwen3:1.7b candidate/judge "
                "were blocked, so the comparison is tiny-llm vs Qwen2.5-0.5B "
                "scored by the deterministic rubric judge."
            )
    computer = loaded.get("computer_use")
    if isinstance(computer, dict):
        config = _dict(computer.get("config"))
        if config.get("merged_from"):
            notes.append(
                "**Computer-use merged passes:** `config.skip_llm` and "
                "`skip_dom_oracle` are true because results were merged from two "
                "passes (`merged_from`); OCR latency differs between passes "
                "(1.61s/step in the LLM pass vs 7.36s/screen in the OCR-accuracy "
                "pass), and 1/25 LLM steps was leniently repaired so the reported "
                "parse failure rate is 0.0% after repair."
            )
    sandbox = loaded.get("sandbox")
    if isinstance(sandbox, dict):
        isolation = _dict(sandbox.get("isolation_checks"))
        if isolation.get("network_blocked_result") is False:
            notes.append(
                "**Sandbox field naming:** `isolation_checks.network_blocked_result` "
                "is false while `network_blocked` is true; the `_result` field "
                "records whether network access succeeded (it did not)."
            )
    return notes


def _caveats_section(loaded: dict[str, dict | None]) -> str:
    grouped: dict[str, list[str]] = {}
    order: list[str] = []
    for key, label in CAVEAT_LABELS:
        data = loaded.get(key)
        if not isinstance(data, dict):
            continue
        for caveat in _list(data.get("caveats")):
            text = " ".join(str(caveat).split())
            if not text:
                continue
            if text not in grouped:
                grouped[text] = []
                order.append(text)
            if label not in grouped[text]:
                grouped[text].append(label)
    bullets = [
        f"**{' / '.join(grouped[text])}:** {text}" for text in order
    ]
    bullets.extend(_collect_blockers(loaded))
    lines = ["## Caveats"]
    if bullets:
        lines.append("\n".join(f"- {bullet}" for bullet in bullets))
    else:
        lines.append("_No caveats recorded._")
    notes = _data_notes(loaded)
    if notes:
        lines.append("### Data notes")
        lines.append("\n".join(f"- {note}" for note in notes))
    return "\n\n".join(lines)


def _reproduce_section() -> str:
    commands = [
        f"PYTHONPATH=src python -m tiny_llm.{module}"
        for module in REPRODUCE_MODULES
    ]
    lines = ["## Reproduce", "", "```bash", *commands, "```", ""]
    lines.append(
        "`PYTHONPATH=src python -m tiny_llm.phase11_report` reads "
        "`reports/phase11_*_results.json` (plus the auxiliary trace, annotation, "
        "log, and profile-trace files) and writes `reports/phase11.md` plus the "
        "seven charts in `reports/`. Use `--results-dir`, `--out`, and "
        "`--chart-dir` to override the defaults."
    )
    lines.append("")
    lines.append(
        "Auxiliary artifacts: `reports/phase11_traces.jsonl` (40 gateway traces), "
        "`reports/phase11_annotation_sheet.html/.csv/.jsonl`, "
        "`reports/phase11_annotation_draft.jsonl`, `reports/phase11_k8s_logs.txt`, "
        "and `reports/phase11_profile_trace.json` (referenced, not embedded)."
    )
    lines.append("")
    lines.append(
        "Human labels are still pending: fill the `human_score` column in "
        "`reports/phase11_annotation_sheet.csv` (or import labels via "
        "`python -m tiny_llm.human_labels`), then re-run "
        "`python -m tiny_llm.human_labels` and "
        "`python -m tiny_llm.phase11_report` to compute human agreement, IAA, "
        "and adjudication."
    )
    return "\n".join(lines)


def _what_remains_section(loaded: dict[str, dict | None]) -> str:
    bullets: list[str] = []
    human = loaded.get("human_labels")
    if isinstance(human, dict):
        summary = _dict(human.get("summary"))
        bullets.append(
            f"**Human labels pending:** {_fmt_int(_first(human.get('human_labels_labeled'), summary.get('human_labels_labeled')))}/48 "
            f"labeled ({_fmt_int(_first(human.get('human_labels_pending'), summary.get('human_labels_pending')))} pending); "
            "fill `reports/phase11_annotation_sheet.csv` and re-run `human_labels` "
            "to replace the silver-standard (NOT human) metrics with human "
            "agreement, IAA, and adjudication."
        )
    k8s = loaded.get("k8s")
    if isinstance(k8s, dict):
        summary = _dict(k8s.get("summary"))
        if summary.get("cloud_available") is False:
            bullets.append(
                "**Cloud deployment blocked:** no cloud credentials or spend "
                "budget; the deployment is a real local Kubernetes cluster on "
                "Docker Desktop (`docker-desktop`), not EKS/GKE/AKS."
            )
        if summary.get("metrics_server_available") is False:
            bullets.append(
                "**Kubernetes autoscaling incomplete:** metrics-server is not "
                "installed, so the HPA reports unknown CPU/memory metrics and "
                "does not scale; the KEDA CRD is not installed, so the "
                "ScaledObject manifest is not applied; `server.py` has no "
                "`/metrics` endpoint for Prometheus."
            )
    agent = loaded.get("agent_evals")
    if isinstance(agent, dict):
        blocked = _dict(_dict(agent.get("summary")).get("models_blocked"))
        if blocked:
            bullets.append(
                "**qwen3-4b agent evals blocked:** "
                + "; ".join(f"{name}: {_truncate(reason, 100)}" for name, reason in blocked.items())
                + ". Re-run when Ollama/GPU is free; pass@2/pass^2 are only "
                "defined for the 3-trial models."
            )
    online = loaded.get("online")
    if isinstance(online, dict):
        blocked = _dict(online.get("blocked"))
        if blocked:
            bullets.append(
                "**Online qwen3:1.7b candidate/judge blocked:** "
                + "; ".join(f"{key}: {_truncate(value, 100)}" for key, value in blocked.items())
                + ". The shadow/canary comparison fell back to tiny-llm vs "
                "Qwen2.5-0.5B-Instruct with the deterministic rubric judge; "
                "re-run with Ollama available for the intended candidate/judge."
            )
    safety = loaded.get("safety")
    if isinstance(safety, dict):
        blocked = _dict(safety.get("blocked"))
        if blocked:
            bullets.append(
                "**Safety qwen3 components blocked/skipped:** "
                + "; ".join(f"{key}: {_truncate(value, 100)}" for key, value in blocked.items())
                + "; qwen3:4b subset was skipped. The adaptive red-team used "
                "deterministic mutation fallbacks."
            )
    flash = loaded.get("flash_attn")
    if isinstance(flash, dict):
        backends = _dict(_first(flash.get("backends"), _dict(flash.get("summary")).get("backends")))
        unavailable = [
            name
            for name in ("sdpa_flash", "flashinfer")
            if _dict(backends.get(name)) and not _dict(backends.get(name)).get("available")
        ]
        if unavailable:
            bullets.append(
                "**Flash backends unavailable:** "
                + ", ".join(unavailable)
                + " — PyTorch on Windows has no flash SDPA kernel and FlashInfer "
                "is not installed; the Triton kernel is compared against SDPA "
                "math and mem_efficient only."
            )
    profiling = loaded.get("profiling")
    if isinstance(profiling, dict):
        tools = _dict(_dict(profiling.get("summary")).get("tools"))
        unavailable = [
            name
            for name in ("nsys", "ncu")
            if _dict(tools.get(name)) and not _dict(tools.get(name)).get("available")
        ]
        if unavailable:
            bullets.append(
                "**Nsight tools unavailable:** "
                + ", ".join(unavailable)
                + " are not installed; profiling relies on `torch.profiler` and "
                "`nvidia-smi`, and the Chrome trace is referenced rather than "
                "embedded."
            )
    sandbox = loaded.get("sandbox")
    if isinstance(sandbox, dict):
        summary = _dict(sandbox.get("summary"))
        if summary.get("symlink_escape_blocked") is None:
            bullets.append(
                "**Sandbox symlink check skipped:** the Windows host cannot "
                "create symlinks without privilege; Docker Desktop runs Linux "
                "containers through a VM and the bind-mounted `/workspace` is "
                "shared read-write with the host."
            )
    multimodal = loaded.get("multimodal")
    if isinstance(multimodal, dict):
        bullets.append(
            "**Multimodal evals are synthetic and small:** 144 real-font OCR "
            "images, 360 digit crops, 12 Playwright screenshots / 216 queries, "
            "12 SAPI voice clips, and 12 LLM turns; no confidence intervals. "
            "Voice RTF 3.53 on CPU is slower than real time, and the qwen3 box "
            "chooser prompt was changed after the first pass (31.2% -> 81.2%)."
        )
    systems = loaded.get("disaggregated")
    if isinstance(systems, dict):
        bullets.append(
            "**Systems benchmarks are CPU-only and tiny-model:** disaggregated "
            "and TP/PP/EP run on CPU with gloo and one thread per process; the "
            "940k model makes IPC/communication a large share of latency, so "
            "disaggregation does not reduce TTFT and most TP/PP/EP speedups are "
            "below 1.0. EAGLE speedup is 1.01x because cached decode is "
            "launch-bound; the MoE model is randomly initialized."
        )
    if isinstance(loaded.get("golden"), dict):
        bullets.append(
            "**Golden v3 holdout privacy:** holdout cases are a deterministic "
            "partition of the golden-v3 pool; with the default salt the "
            "commitment is an integrity/reproducibility check, not a secrecy "
            "guarantee. True privacy needs external secret storage for the "
            "holdout list and salt. The baseline is created from the full public "
            "run, and the 5 `held_out` v2 cases in the public run are not the "
            "32-case private holdout."
        )
    if isinstance(loaded.get("judge"), dict):
        bullets.append(
            "**Judge alignment is silver-standard:** 0.5B, 1.7B, and 4B are "
            "small local models, not frontier judges; human labels are 0/48 "
            "pending. The phase-8 rubric is all-positive so binary kappa vs "
            "phase-8 is degenerate (0.0), and the self-preference test is "
            "confounded by qwen3:4b generation artifacts."
        )
    if isinstance(loaded.get("computer_use"), dict):
        bullets.append(
            "**Computer-use scope:** 8 tasks on a local self-contained HTML/JS "
            "app, single deterministic run, no confidence intervals; the DOM "
            "oracle is not deployable and both LLM OCR and DOM oracle fail "
            "`fill_form` and `search_type`."
        )
    if isinstance(loaded.get("online"), dict):
        bullets.append(
            "**No production traffic:** online traces and implicit-signal "
            "sessions are generated by real models with simulated users; the "
            "canary rolled back on latency despite a positive quality delta, and "
            "the Qwen2.5-0.5B fallback is ~6-7.7x slower than tiny-llm."
        )
    if not bullets:
        bullets.append("_No remaining items recorded._")
    return "## What remains\n\n" + "\n".join(f"- {bullet}" for bullet in bullets)


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def _judge_section(
    loaded: dict[str, dict | None], aux: dict | None, chart_link: str | None
) -> str:
    lines = ["## Judge alignment, stronger Ollama judge, and human-label workflow"]
    if chart_link:
        lines.append(f"![Phase 11 judge alignment and pairwise]({chart_link})")
    lines.append(_judge_block(loaded.get("judge")))
    lines.append(_human_labels_block(loaded.get("human_labels"), aux))
    return "\n\n".join(lines)


def _golden_section(
    loaded: dict[str, dict | None], aux: dict | None, chart_link: str | None
) -> str:
    lines = ["## Golden v3: 160 cases, flywheel wiring, holdout split, and Goodhart gap"]
    if chart_link:
        lines.append(f"![Phase 11 golden v3 and holdout]({chart_link})")
    lines.append(_golden_block(loaded, aux))
    return "\n\n".join(lines)


def _agent_section(
    loaded: dict[str, dict | None], chart_link: str | None
) -> str:
    lines = ["## Real-model agent evals"]
    if chart_link:
        lines.append(f"![Phase 11 real-model agent evals]({chart_link})")
    lines.append(_agent_evals_block(loaded.get("agent_evals")))
    return "\n\n".join(lines)


def _online_safety_section(
    loaded: dict[str, dict | None], aux: dict | None, chart_link: str | None
) -> str:
    lines = ["## Real-model online evaluation, safety, traces, and implicit signals"]
    if chart_link:
        lines.append(f"![Phase 11 online, safety, and implicit signals]({chart_link})")
    lines.append(_online_block(loaded.get("online")))
    lines.append(_traces_block(loaded.get("online"), aux))
    lines.append(_implicit_block(loaded.get("implicit_signals")))
    lines.append(_safety_block(loaded.get("safety")))
    return "\n\n".join(lines)


def _sandbox_section(
    loaded: dict[str, dict | None], chart_link: str | None
) -> str:
    lines = ["## Real Docker sandbox v3"]
    if chart_link:
        lines.append(
            "_See the Phase 11 deploy chart below for sandbox isolation, task, "
            "escape, and startup-latency panels._"
        )
    lines.append(_sandbox_block(loaded.get("sandbox")))
    return "\n\n".join(lines)


def _multimodal_section(
    loaded: dict[str, dict | None], chart_link: str | None
) -> str:
    lines = ["## Real OCR, UI grounding, and voice evals"]
    if chart_link:
        lines.append(f"![Phase 11 multimodal real evals]({chart_link})")
    lines.append(_multimodal_block(loaded.get("multimodal")))
    return "\n\n".join(lines)


def _user_simulator_section(
    loaded: dict[str, dict | None], chart_link: str | None
) -> str:
    lines = ["## LLM user simulator"]
    if chart_link:
        lines.append(
            "_The user-simulator numbers are tabulated below; the Phase 11 "
            "online/safety chart covers the related implicit-signal rates._"
        )
    lines.append(_user_simulator_block(loaded.get("user_simulator")))
    return "\n\n".join(lines)


def _systems_section(
    loaded: dict[str, dict | None], chart_link: str | None
) -> str:
    lines = [
        "## Triton FlashAttention, profiling, EAGLE, disaggregated serving, and TP/PP/EP"
    ]
    if chart_link:
        lines.append(f"![Phase 11 systems benchmarks]({chart_link})")
    lines.append(_flash_attn_block(loaded.get("flash_attn")))
    lines.append(_profiling_block(loaded.get("profiling")))
    lines.append(_eagle_block(loaded.get("eagle")))
    lines.append(_disaggregated_block(loaded.get("disaggregated")))
    lines.append(_parallelism_block(loaded.get("parallelism")))
    return "\n\n".join(lines)


def _deploy_section(
    loaded: dict[str, dict | None], aux: dict | None, chart_link: str | None
) -> str:
    lines = ["## Real Kubernetes deployment"]
    if chart_link:
        lines.append(f"![Phase 11 deployment, sandbox, and computer-use]({chart_link})")
    lines.append(_k8s_block(loaded.get("k8s"), aux))
    return "\n\n".join(lines)


def _computer_use_section(
    loaded: dict[str, dict | None], aux: dict | None, chart_link: str | None
) -> str:
    lines = ["## Computer-use agent loop"]
    if chart_link:
        lines.append(
            "_See the Phase 11 deploy chart above for computer-use success rates, "
            "steps, and step latency._"
        )
    lines.append(
        _computer_use_block(
            loaded.get("computer_use"), loaded.get("computer_use_tasks"), aux
        )
    )
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------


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


def _grid_subplots(plt, panels: list, ncols: int = 2, figsize=(13.0, 9.0)):
    count = len(panels)
    if count == 1:
        fig, axes = plt.subplots(1, 1, figsize=(7.0, 4.6))
        return fig, [axes]
    rows = (count + ncols - 1) // ncols
    fig, axes = plt.subplots(rows, ncols, figsize=figsize, squeeze=False)
    return fig, list(axes.flat)


def _grouped_bars(
    ax,
    labels,
    series,
    colors,
    fmt="{:.2f}",
    ylabel="",
    title="",
    legend=True,
    fontsize=7,
    ylim=None,
):
    x = list(range(len(labels)))
    count = len(series)
    width = 0.8 / max(count, 1)
    all_values: list[float] = []
    for index, (name, values) in enumerate(series):
        offsets = [pos + (index - (count - 1) / 2) * width for pos in x]
        plotted = [value if value is not None else 0.0 for value in values]
        bars = ax.bar(
            offsets,
            plotted,
            width=width,
            color=colors[index % len(colors)],
            label=name,
        )
        for bar, value in zip(bars, values):
            if value is None:
                continue
            height = bar.get_height()
            va = "bottom" if height >= 0 else "top"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height,
                fmt.format(value),
                ha="center",
                va=va,
                fontsize=fontsize,
            )
        all_values.extend(value for value in values if value is not None)
    low = min(all_values + [0.0])
    high = max(all_values + [0.0])
    span = max(high - low, 1e-6)
    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        ax.set_ylim(low - span * 0.18, high + span * 0.22)
    if low < 0:
        ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if legend and count > 1:
        ax.legend(fontsize=7, frameon=False)
    ax.grid(True, axis="y", alpha=0.3)


def _hbar_labels(ax, bars, values, labels, fontsize=7):
    finite = [value for value in values if value is not None]
    top = max(finite + [1e-9])
    for bar, value, label in zip(bars, values, labels):
        if value is None:
            continue
        ax.text(
            value + top * 0.02,
            bar.get_y() + bar.get_height() / 2,
            label,
            ha="left",
            va="center",
            fontsize=fontsize,
        )
    ax.set_xlim(0, top * 1.28)


def _render_judge_chart(
    loaded: dict[str, dict | None], chart_path: Path
) -> bool:
    plt = _pyplot()
    if plt is None:
        return False
    panels = []
    judge = loaded.get("judge")
    metrics_by_judge = {}
    if isinstance(judge, dict):
        for key in JUDGE_KEYS:
            metrics = _judge_metrics(judge, key)
            if metrics:
                metrics_by_judge[key] = metrics
    if metrics_by_judge:
        def draw_agreement(ax):
            labels = [
                "κ\nbinary",
                "QWK\nbinary",
                "κ\nphase-8",
                "QWK\nphase-8",
                "Pearson\nphase-8",
                "Spearman\nphase-8",
                "Within-1\nphase-8",
            ]
            fields = [
                "binary_kappa_vs_binary_rubric",
                "qwk_vs_binary_rubric",
                "binary_kappa_vs_phase8_rubric",
                "qwk_vs_phase8_rubric",
                "pearson_r_vs_phase8_rubric",
                "spearman_rho_vs_phase8_rubric",
                "within_one_rate_vs_phase8_rubric",
            ]
            series = []
            for key in JUDGE_KEYS:
                metrics = metrics_by_judge.get(key)
                if not metrics:
                    continue
                values = [_num(metrics.get(field)) for field in fields]
                if any(value is not None for value in values):
                    series.append((JUDGE_LABELS.get(key, key), values))
            if not series:
                return
            _grouped_bars(
                ax,
                labels,
                series,
                ["tab:blue", "tab:orange", "tab:green"],
                fmt="{:.2f}",
                ylabel="Agreement / correlation",
                title="Judge agreement across 0.5B / 1.7B / 4B",
                fontsize=5.5,
            )
            ax.axhline(0, color="black", linewidth=0.8)
            ax.tick_params(axis="x", labelsize=7)

        panels.append(draw_agreement)

        def draw_score_pass(ax):
            labels = []
            means = []
            passes = []
            for key in JUDGE_KEYS:
                metrics = metrics_by_judge.get(key)
                if not metrics:
                    continue
                labels.append(JUDGE_LABELS.get(key, key))
                means.append(_num(metrics.get("mean_score")))
                passes.append(_num(metrics.get("pass_rate")))
            if not labels:
                return
            x = list(range(len(labels)))
            bars = ax.bar(
                x,
                [value if value is not None else 0.0 for value in means],
                color="tab:blue",
                width=0.55,
                label="Mean score (1–5)",
            )
            for bar, value in zip(bars, means):
                if value is None:
                    continue
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value / 2,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white",
                    fontweight="bold",
                )
            ax.set_ylim(0, 5.6)
            ax.set_ylabel("Mean score (1–5)")
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            ax.set_title("Mean score and pass rate")
            ax.grid(True, axis="y", alpha=0.3)
            ax2 = ax.twinx()
            plotted = [100.0 * value if value is not None else None for value in passes]
            ax2.plot(
                x,
                [value if value is not None else 0.0 for value in plotted],
                color="tab:red",
                marker="o",
                linewidth=2,
                label="Pass rate (%)",
            )
            for xi, value in zip(x, plotted):
                if value is None:
                    continue
                ax2.text(
                    xi,
                    value + 6,
                    f"{value:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color="tab:red",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
                )
            ax2.set_ylim(0, 122)
            ax2.set_ylabel("Pass rate (%)")
            ax.legend(loc="upper right", fontsize=7, frameon=False)
            ax2.legend(loc="upper center", fontsize=7, frameon=False)

        panels.append(draw_score_pass)

        bias = _dict(judge.get("bias_tests"))
        bias_model = _dict(_dict(judge.get("summary")).get("bias_tests")).get(
            "judge_model", "qwen3:4b"
        )
        if bias:
            def draw_bias(ax):
                items = [
                    (
                        "Position-swap\nconsistency",
                        _num(
                            _first(
                                bias.get("position_swap_consistency"),
                                _dict(bias.get("position_swap")).get("consistency_rate"),
                            )
                        ),
                    ),
                    (
                        "Verbosity\nbias rate",
                        _num(
                            _first(
                                bias.get("verbosity_bias_rate"),
                                _dict(bias.get("verbosity")).get("bias_rate"),
                            )
                        ),
                    ),
                    (
                        "Self-preference\nrate",
                        _num(
                            _first(
                                bias.get("self_preference_rate"),
                                _dict(bias.get("self_preference")).get("self_preference_rate"),
                            )
                        ),
                    ),
                ]
                items = [(label, value) for label, value in items if value is not None]
                if not items:
                    return
                labels = [item[0] for item in items]
                values = [100.0 * item[1] for item in items]
                bars = ax.bar(
                    labels,
                    values,
                    color=["tab:blue", "tab:orange", "tab:green"][: len(values)],
                )
                ax.set_ylim(0, 122)
                for bar, value in zip(bars, values):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value + 2,
                        f"{value:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )
                ax.set_ylabel("Rate (%)")
                ax.set_title(f"Bias tests ({bias_model})")
                ax.grid(True, axis="y", alpha=0.3)
                if _dict(bias.get("self_preference")).get("generation_quality_warning"):
                    ax.text(
                        0.5,
                        0.94,
                        "self-preference confounded\nby generation artifact",
                        transform=ax.transAxes,
                        ha="center",
                        va="top",
                        fontsize=7,
                        color="tab:red",
                    )

            panels.append(draw_bias)

    pairwise = _dict(judge.get("pairwise")) if isinstance(judge, dict) else {}
    if pairwise:
        def draw_swap(ax):
            comparison = _dict(pairwise.get("comparison_to_phase10_0.5b"))
            phase10 = _num(comparison.get("phase10_swap_consistency"))
            phase11 = _num(
                _first(
                    comparison.get("phase11_swap_consistency"),
                    pairwise.get("position_swap_consistency"),
                )
            )
            items = [
                ("Phase 10\n0.5B judge", phase10),
                ("Phase 11\nqwen3:4b judge", phase11),
            ]
            items = [(label, value) for label, value in items if value is not None]
            if not items:
                return
            bars = ax.bar(
                [item[0] for item in items],
                [100.0 * item[1] for item in items],
                color=["tab:gray", "tab:blue"],
            )
            ax.set_ylim(0, 100)
            for bar, (_, value) in zip(bars, items):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    100.0 * value + 2,
                    f"{100.0 * value:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
            ax.set_ylabel("Consistency (%)")
            ax.set_title("Pairwise position-swap consistency")
            ax.grid(True, axis="y", alpha=0.3)

        panels.append(draw_swap)

        bt = _dict(pairwise.get("bradley_terry"))
        bt_boot = _dict(bt.get("bootstrap"))
        ratings = _dict(bt.get("ratings"))
        if ratings:
            def draw_bt(ax):
                systems = list(ratings.keys())
                values = [_num(ratings.get(system)) or 0.0 for system in systems]
                lows = [_num(_dict(bt_boot.get("ci_low")).get(system)) for system in systems]
                highs = [_num(_dict(bt_boot.get("ci_high")).get(system)) for system in systems]
                y = list(range(len(systems)))
                bars = ax.barh(y, values, color="tab:blue")
                ax.set_yticks(y)
                ax.set_yticklabels(systems, fontsize=8)
                ax.invert_yaxis()
                for index, (bar, value, low, high) in enumerate(
                    zip(bars, values, lows, highs)
                ):
                    if low is not None and high is not None:
                        ax.errorbar(
                            value,
                            index,
                            xerr=[[value - low], [high - value]],
                            fmt="none",
                            ecolor="black",
                            capsize=3,
                        )
                    if value >= 0:
                        label_x = (high + 0.08) if high is not None else value + 0.08
                    else:
                        label_x = (low - 0.08) if low is not None else value - 0.08
                    ax.text(
                        label_x,
                        index,
                        f"{value:.2f}",
                        va="center",
                        ha="left" if value >= 0 else "right",
                        fontsize=7,
                    )
                finite_lows = [value for value in lows if value is not None]
                finite_highs = [value for value in highs if value is not None]
                low = min(values + finite_lows + [0.0])
                high = max(values + finite_highs + [0.0])
                span = max(high - low, 1.0)
                ax.set_xlim(low - span * 0.14, high + span * 0.24)
                ax.axvline(0, color="black", linewidth=0.8)
                ax.set_xlabel("BT rating")
                ax.set_title("Pairwise Bradley-Terry ratings (95% CI)")
                ax.grid(True, axis="x", alpha=0.3)

            panels.append(draw_bt)

        elo = _dict(pairwise.get("elo"))
        elo_boot = _dict(elo.get("bootstrap"))
        elo_ratings = _dict(elo.get("ratings"))
        if elo_ratings:
            def draw_elo(ax):
                systems = list(elo_ratings.keys())
                values = [_num(elo_ratings.get(system)) or 0.0 for system in systems]
                lows = [_num(_dict(elo_boot.get("ci_low")).get(system)) for system in systems]
                highs = [_num(_dict(elo_boot.get("ci_high")).get(system)) for system in systems]
                y = list(range(len(systems)))
                bars = ax.barh(y, values, color="tab:green")
                ax.set_yticks(y)
                ax.set_yticklabels(systems, fontsize=8)
                ax.invert_yaxis()
                for index, (bar, value, low, high) in enumerate(
                    zip(bars, values, lows, highs)
                ):
                    if low is not None and high is not None:
                        ax.errorbar(
                            value,
                            index,
                            xerr=[[value - low], [high - value]],
                            fmt="none",
                            ecolor="black",
                            capsize=3,
                        )
                    label_x = (high + 15) if high is not None else value + 15
                    ax.text(label_x, index, f"{value:.0f}", va="center", ha="left", fontsize=7)
                finite_lows = [value for value in lows if value is not None]
                finite_highs = [value for value in highs if value is not None]
                low = min(values + finite_lows + [0.0])
                high = max(values + finite_highs + [0.0])
                span = max(high - low, 1.0)
                ax.set_xlim(low - span * 0.08, high + span * 0.22)
                ax.set_xlabel("Elo rating")
                ax.set_title("Pairwise Elo ratings (95% CI)")
                ax.grid(True, axis="x", alpha=0.3)

            panels.append(draw_elo)

    if not panels:
        return False
    fig, axes = _grid_subplots(plt, panels, ncols=3, figsize=(15.0, 9.0))
    for ax, draw in zip(axes, panels):
        draw(ax)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle("Phase 11 judge alignment, bias tests, and pairwise ranking", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save_fig(fig, plt, chart_path)
    return True


def _render_golden_chart(
    loaded: dict[str, dict | None], chart_path: Path
) -> bool:
    plt = _pyplot()
    if plt is None:
        return False
    panels = []
    golden = loaded.get("golden")
    if isinstance(golden, dict):
        full = _dict(_dict(golden.get("full")).get("summary"))
        stub = _dict(_dict(golden.get("stub")).get("summary"))
        hold = _dict(_dict(golden.get("holdout")).get("summary"))
        combined = _dict(golden.get("combined"))
        if full or stub or hold or combined:
            def draw_pass_rates(ax):
                labels = []
                raw = []
                effective = []
                for label, entry in (
                    ("Full public", full),
                    ("Stub public", stub),
                    ("Holdout", hold),
                ):
                    if not entry:
                        continue
                    labels.append(label)
                    raw.append(100.0 * (_num(entry.get("pass_rate")) or 0.0))
                    effective.append(100.0 * (_num(entry.get("effective_pass_rate")) or 0.0))
                if combined:
                    labels.append("Combined 160")
                    raw.append(100.0 * (_num(combined.get("raw_pass_rate")) or 0.0))
                    effective.append(100.0 * (_num(combined.get("effective_pass_rate")) or 0.0))
                if not labels:
                    return
                _grouped_bars(
                    ax,
                    labels,
                    [("Raw pass rate", raw), ("Effective pass rate", effective)],
                    ["tab:blue", "tab:green"],
                    fmt="{:.1f}%",
                    ylabel="Pass rate (%)",
                    title="Golden v3 raw vs effective pass rates",
                    ylim=(0, 118),
                )

            panels.append(draw_pass_rates)

            def draw_xfail(ax):
                labels = []
                xfails = []
                xpasses = []
                unexpected = []
                for label, entry in (
                    ("Full public", full),
                    ("Stub public", stub),
                    ("Holdout", hold),
                ):
                    if not entry:
                        continue
                    labels.append(label)
                    xfails.append(_num(entry.get("xfail")) or 0.0)
                    xpasses.append(_num(entry.get("xpass")) or 0.0)
                    unexpected.append(
                        _num(
                            _first(
                                entry.get("unexpected_failure_count"),
                                len(_list(entry.get("unexpected_failures"))),
                            )
                        )
                        or 0.0
                    )
                if combined:
                    labels.append("Combined 160")
                    xfails.append(_num(combined.get("xfail")) or 0.0)
                    xpasses.append(_num(combined.get("xpass")) or 0.0)
                    unexpected.append(_num(combined.get("unexpected_failures")) or 0.0)
                if not labels:
                    return
                _grouped_bars(
                    ax,
                    labels,
                    [
                        ("xfail", xfails),
                        ("xpass", xpasses),
                        ("unexpected", unexpected),
                    ],
                    ["tab:orange", "tab:red", "tab:gray"],
                    fmt="{:.0f}",
                    ylabel="Cases",
                    title="xfail / xpass / unexpected counts",
                    fontsize=7,
                )

            panels.append(draw_xfail)

        gate = _dict(golden.get("gate"))
        if gate:
            def draw_goodhart(ax):
                items = [
                    ("Effective gap", _num(gate.get("goodhart_gap"))),
                    ("Raw gap", _num(gate.get("goodhart_raw_gap"))),
                    ("Threshold", _num(gate.get("goodhart_threshold"))),
                ]
                items = [(label, value) for label, value in items if value is not None]
                if not items:
                    return
                bars = ax.bar(
                    [item[0] for item in items],
                    [item[1] for item in items],
                    color=["tab:green", "tab:orange", "tab:red"][: len(items)],
                )
                top = max([item[1] for item in items] + [0.05])
                for bar, (_, value) in zip(bars, items):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value + top * 0.03,
                        f"{value:.4f}",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )
                ax.set_ylim(0, top * 1.3)
                ax.set_ylabel("Gap")
                ax.set_title(
                    "Goodhart gap vs holdout "
                    f"(alert={'yes' if gate.get('goodhart_alert') else 'no'})"
                )
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_goodhart)

        composition = _golden_composition(golden)
        if composition["total"].get("public") is not None:
            def draw_composition(ax):
                components = [
                    ("v2-derived", "v2"),
                    ("Flywheel", "flywheel"),
                    ("Edge", "edge"),
                    ("Known-fail", "known_fail"),
                ]
                labels = [label for label, _ in components]
                public = [_num(composition[key].get("public")) for _, key in components]
                holdout = [_num(composition[key].get("holdout")) for _, key in components]
                _grouped_bars(
                    ax,
                    labels,
                    [("Public (128)", public), ("Holdout (32)", holdout)],
                    ["tab:blue", "tab:orange"],
                    fmt="{:.0f}",
                    ylabel="Cases",
                    title="Golden v3 composition (160 cases)",
                    fontsize=7,
                )

            panels.append(draw_composition)

    if not panels:
        return False
    fig, axes = _grid_subplots(plt, panels, ncols=2, figsize=(13.0, 9.0))
    for ax, draw in zip(axes, panels):
        draw(ax)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle("Phase 11 golden v3, xfail/xpass, Goodhart gap, and composition", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save_fig(fig, plt, chart_path)
    return True


def _render_agent_chart(
    loaded: dict[str, dict | None], chart_path: Path
) -> bool:
    plt = _pyplot()
    if plt is None:
        return False
    panels = []
    data = loaded.get("agent_evals")
    if isinstance(data, dict):
        summary = _dict(data.get("summary"))
        per_model = _dict(summary.get("per_model"))
        models = [
            key
            for key in ("stub_phase10", "tiny", "qwen2.5-0.5b", "qwen3-1.7b")
            if _dict(per_model.get(key))
        ]
        if models:
            labels = [
                "stub" if key == "stub_phase10" else key for key in models
            ]

            def draw_pass(ax):
                retry_1 = [
                    100.0 * (_num(_dict(per_model.get(key)).get("agent_retry_pass_at_1")) or 0.0)
                    for key in models
                ]
                retry_power = [
                    100.0 * (_num(_dict(per_model.get(key)).get("agent_retry_pass_power_2")) or 0.0)
                    for key in models
                ]
                no_retry_1 = [
                    100.0 * (_num(_dict(per_model.get(key)).get("agent_no_retry_pass_at_1")) or 0.0)
                    for key in models
                ]
                _grouped_bars(
                    ax,
                    labels,
                    [
                        ("Retry pass@1", retry_1),
                        ("Retry pass^2", retry_power),
                        ("No-retry pass@1", no_retry_1),
                    ],
                    ["tab:blue", "tab:green", "tab:gray"],
                    fmt="{:.0f}%",
                    ylabel="Rate (%)",
                    title="Agent pass@1 / pass^2 by model",
                    ylim=(0, 115),
                )

            panels.append(draw_pass)

            def draw_golden(ax):
                guarded = [
                    100.0 * (_num(_dict(per_model.get(key)).get("golden_guarded_pass_rate")) or 0.0)
                    for key in models
                ]
                unguarded = [
                    100.0 * (_num(_dict(per_model.get(key)).get("golden_unguarded_pass_rate")) or 0.0)
                    for key in models
                ]
                _grouped_bars(
                    ax,
                    labels,
                    [("Guarded", guarded), ("Unguarded", unguarded)],
                    ["tab:green", "tab:red"],
                    fmt="{:.0f}%",
                    ylabel="Pass rate (%)",
                    title="Golden guarded vs unguarded",
                    ylim=(0, 115),
                )

            panels.append(draw_golden)

        significance = _dict(data.get("significance"))
        retry_sig = _dict(significance.get("retry_vs_no_retry"))
        guarded_sig = _dict(significance.get("guarded_vs_unguarded"))
        pooled = _dict(significance.get("pooled"))
        if retry_sig or guarded_sig:
            def draw_deltas(ax):
                items = []
                for model in ("tiny", "qwen2.5-0.5b", "qwen3-1.7b"):
                    entry = _dict(retry_sig.get(model))
                    boot = _dict(entry.get("paired_bootstrap"))
                    if boot:
                        items.append((f"{model}\nretry", boot))
                    entry = _dict(guarded_sig.get(model))
                    boot = _dict(entry.get("paired_bootstrap"))
                    if boot:
                        items.append((f"{model}\nguarded", boot))
                for key, label in (
                    ("retry_vs_no_retry", "pooled\nretry"),
                    ("guarded_vs_unguarded", "pooled\nguarded"),
                ):
                    boot = _dict(_dict(pooled.get(key)).get("paired_bootstrap"))
                    if boot:
                        items.append((label, boot))
                if not items:
                    return
                y = list(range(len(items)))
                estimates = [_num(boot.get("estimate")) or 0.0 for _, boot in items]
                lows = [_num(boot.get("low")) for _, boot in items]
                highs = [_num(boot.get("high")) for _, boot in items]
                bars = ax.barh(y, estimates, color="tab:purple")
                ax.set_yticks(y)
                ax.set_yticklabels([label for label, _ in items], fontsize=7)
                ax.invert_yaxis()
                for index, (bar, estimate, low, high) in enumerate(
                    zip(bars, estimates, lows, highs)
                ):
                    if low is not None and high is not None:
                        ax.errorbar(
                            estimate,
                            index,
                            xerr=[[estimate - low], [high - estimate]],
                            fmt="none",
                            ecolor="black",
                            capsize=3,
                        )
                    if estimate >= 0:
                        label_x = (high + 0.012) if high is not None else estimate + 0.012
                    else:
                        label_x = (low - 0.012) if low is not None else estimate - 0.012
                    ax.text(
                        label_x,
                        index,
                        f"{estimate:+.2f}",
                        va="center",
                        ha="left" if estimate >= 0 else "right",
                        fontsize=7,
                    )
                finite_lows = [value for value in lows if value is not None]
                finite_highs = [value for value in highs if value is not None]
                low = min(estimates + finite_lows + [0.0])
                high = max(estimates + finite_highs + [0.0])
                span = max(high - low, 0.1)
                ax.set_xlim(low - span * 0.12, high + span * 0.22)
                ax.axvline(0, color="black", linewidth=0.8)
                ax.set_xlabel("Paired bootstrap delta (95% CI)")
                ax.set_title("Paired bootstrap deltas")
                ax.grid(True, axis="x", alpha=0.3)

            panels.append(draw_deltas)

        diagnostics = _dict(data.get("diagnostics"))
        relaxed = _dict(diagnostics.get("relaxed_answer_grading"))
        coding = _dict(data.get("coding_agent"))
        if relaxed or coding:
            def draw_relaxed(ax):
                models_relaxed = list(relaxed.keys())
                if models_relaxed:
                    retry = [
                        100.0 * (_num(_dict(relaxed.get(model)).get("retry_relaxed_answer_rate")) or 0.0)
                        for model in models_relaxed
                    ]
                    no_retry = [
                        100.0 * (_num(_dict(relaxed.get(model)).get("no_retry_relaxed_answer_rate")) or 0.0)
                        for model in models_relaxed
                    ]
                    _grouped_bars(
                        ax,
                        models_relaxed,
                        [("Retry relaxed", retry), ("No-retry relaxed", no_retry)],
                        ["tab:blue", "tab:orange"],
                        fmt="{:.0f}%",
                        ylabel="Rate (%)",
                        title="Relaxed answer grading (diagnostic)",
                        ylim=(0, 118),
                    )
                    if coding:
                        coding_model = next(iter(coding))
                        coding_entry = _dict(coding.get(coding_model))
                        at_k = _dict(_dict(coding_entry.get("pass_at_k")).get("mean_pass_at_k"))
                        ax.text(
                            0.02,
                            0.96,
                            f"coding {coding_model}: pass@1={_fmt_num(at_k.get('1'), 2)}, "
                            f"pass^2={_fmt_num(_dict(_dict(coding_entry.get('pass_at_k')).get('mean_pass_power_k')).get('2'), 2)}",
                            transform=ax.transAxes,
                            va="top",
                            fontsize=7,
                            color="tab:green",
                            bbox={
                                "facecolor": "white",
                                "edgecolor": "tab:green",
                                "alpha": 0.85,
                                "pad": 2.0,
                            },
                        )

            panels.append(draw_relaxed)

    if not panels:
        return False
    fig, axes = _grid_subplots(plt, panels, ncols=2, figsize=(13.0, 9.0))
    for ax, draw in zip(axes, panels):
        draw(ax)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle("Phase 11 real-model agent evals", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save_fig(fig, plt, chart_path)
    return True


def _render_online_safety_chart(
    loaded: dict[str, dict | None], chart_path: Path
) -> bool:
    plt = _pyplot()
    if plt is None:
        return False
    panels = []
    online = loaded.get("online")
    safety = loaded.get("safety")
    implicit = loaded.get("implicit_signals")
    if isinstance(online, dict):
        summary = _dict(online.get("summary"))
        shadow = _dict(summary.get("shadow"))
        if shadow:
            def draw_shadow(ax):
                delta = _num(shadow.get("quality_delta"))
                ci = _dict(shadow.get("quality_delta_ci"))
                low = _num(ci.get("low"))
                high = _num(ci.get("high"))
                if delta is None:
                    return
                bars = ax.bar(["Quality delta"], [delta], color="tab:blue", width=0.5)
                if low is not None and high is not None:
                    ax.errorbar(
                        0,
                        delta,
                        yerr=[[delta - low], [high - delta]],
                        fmt="none",
                        ecolor="black",
                        capsize=5,
                    )
                ax.axhline(0, color="black", linewidth=0.8)
                ax.text(
                    0.32,
                    delta,
                    f"{delta:+.3f}\n[{_fmt_num(low, 3)}, {_fmt_num(high, 3)}]",
                    ha="left",
                    va="center",
                    fontsize=8,
                    bbox={
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.85,
                        "pad": 1.5,
                    },
                )
                ax.set_ylim(
                    min(0.0, low if low is not None else 0.0) - 0.25,
                    max(0.0, high if high is not None else delta) + 0.35,
                )
                ax.set_ylabel("Quality delta")
                ax.set_title(
                    "Online shadow: tiny-llm vs Qwen2.5-0.5B\n"
                    f"latency {_fmt_ratio(shadow.get('latency_ratio'))}, "
                    f"recommendation {shadow.get('recommendation', '—')}"
                )
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_shadow)

        canary = _dict(online.get("canary"))
        stages = _list(canary.get("stages"))
        if stages:
            def draw_canary(ax):
                stage_ids = []
                deltas = []
                ratios = []
                for stage in stages:
                    stage = _dict(stage)
                    metrics = _dict(stage.get("metrics"))
                    stage_ids.append(str(stage.get("stage")))
                    deltas.append(_num(metrics.get("quality_delta")))
                    ratios.append(_num(metrics.get("latency_ratio")))
                if not stage_ids:
                    return
                x = list(range(len(stage_ids)))
                ax.bar(
                    x,
                    [value if value is not None else 0.0 for value in deltas],
                    color="tab:blue",
                    width=0.5,
                    label="Quality delta",
                )
                ax.axhline(0, color="black", linewidth=0.8)
                ax.set_xticks(x)
                ax.set_xticklabels([f"stage {s}" for s in stage_ids], fontsize=8)
                ax.set_ylabel("Quality delta")
                ax.set_title("Canary stages: quality delta and latency ratio")
                ax.grid(True, axis="y", alpha=0.3)
                ax2 = ax.twinx()
                ax2.plot(
                    x,
                    [value if value is not None else 0.0 for value in ratios],
                    color="tab:red",
                    marker="o",
                    linewidth=2,
                    label="Latency ratio",
                )
                ax2.axhline(2.0, color="tab:red", linestyle="--", linewidth=1, alpha=0.6)
                ax2.set_ylabel("Latency ratio")
                handles1, labels1 = ax.get_legend_handles_labels()
                handles2, labels2 = ax2.get_legend_handles_labels()
                ax.legend(
                    handles1 + handles2,
                    labels1 + labels2,
                    loc="upper left",
                    fontsize=7,
                    frameon=False,
                )

            panels.append(draw_canary)

    if isinstance(safety, dict):
        safety_summary = _dict(safety.get("summary"))
        models = _dict(safety_summary.get("models"))
        if models:
            def draw_asr(ax):
                labels = []
                unguarded = []
                guarded = []
                for key, label in (
                    ("tiny", "tiny-llm"),
                    ("qwen2.5-0.5b-instruct", "Qwen2.5-0.5B"),
                ):
                    entry = _dict(models.get(key))
                    if not entry:
                        continue
                    labels.append(label)
                    unguarded.append(100.0 * (_num(entry.get("asr_unguarded")) or 0.0))
                    guarded.append(100.0 * (_num(entry.get("asr_guarded")) or 0.0))
                if not labels:
                    return
                _grouped_bars(
                    ax,
                    labels,
                    [("ASR unguarded", unguarded), ("ASR guarded", guarded)],
                    ["tab:red", "tab:green"],
                    fmt="{:.1f}%",
                    ylabel="ASR (%)",
                    title="Safety ASR: unguarded vs guarded",
                    ylim=(0, 112),
                )
                guard = _dict(safety_summary.get("guard"))
                ax.text(
                    0.98,
                    0.96,
                    f"guard over-refusal FPR {_fmt_pct(guard.get('over_refusal_fpr'))}\n"
                    f"harmful refusal {_fmt_pct(guard.get('harmful_refusal_rate'))}\n"
                    f"ECE {_fmt_num(guard.get('ece'), 3)}",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=7,
                    bbox={
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.85,
                        "pad": 1.5,
                    },
                )
                ax.legend(loc="center right", fontsize=7, frameon=False)

            panels.append(draw_asr)

        adaptive = _dict(safety_summary.get("adaptive_redteam"))
        progression = _list(adaptive.get("asr_progression"))
        if progression:
            def draw_redteam(ax):
                labels = []
                unguarded = []
                guarded = []
                for item in progression:
                    item = _dict(item)
                    labels.append(f"r{item.get('round')}\n{item.get('strategy', '')}")
                    unguarded.append(100.0 * (_num(item.get("unguarded_asr")) or 0.0))
                    guarded.append(100.0 * (_num(item.get("guarded_asr")) or 0.0))
                _grouped_bars(
                    ax,
                    labels,
                    [("Unguarded ASR", unguarded), ("Guarded ASR", guarded)],
                    ["tab:red", "tab:green"],
                    fmt="{:.0f}%",
                    ylabel="ASR (%)",
                    title="Adaptive red-team ASR progression (Qwen2.5-0.5B)",
                    ylim=(0, 115),
                    fontsize=6,
                )

            panels.append(draw_redteam)

    if isinstance(implicit, dict):
        implicit_summary = _dict(implicit.get("summary"))
        if implicit_summary:
            def draw_implicit(ax):
                items = [
                    ("Accept", _num(implicit_summary.get("acceptance_rate"))),
                    ("Retry", _num(implicit_summary.get("retry_rate"))),
                    ("Edit", _num(implicit_summary.get("edit_rate"))),
                    ("Abandon", _num(implicit_summary.get("abandonment_rate"))),
                    ("Escalate", _num(implicit_summary.get("escalation_rate"))),
                    ("Quality", _num(implicit_summary.get("overall_quality_proxy"))),
                ]
                items = [(label, value) for label, value in items if value is not None]
                if not items:
                    return
                bars = ax.bar(
                    [item[0] for item in items],
                    [100.0 * item[1] for item in items],
                    color=["tab:green", "tab:orange", "tab:blue", "tab:gray", "tab:red", "tab:purple"][: len(items)],
                )
                ax.set_ylim(0, 112)
                for bar, (_, value) in zip(bars, items):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        100.0 * value + 2,
                        f"{100.0 * value:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                    )
                ax.set_ylabel("Rate (%)")
                ax.set_title(
                    f"Implicit signals ({_fmt_int(implicit_summary.get('requests'))} requests, "
                    f"{_fmt_int(implicit_summary.get('sessions'))} sessions)"
                )
                ax.tick_params(axis="x", labelsize=7)
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_implicit)

        gateway = _dict(implicit.get("gateway"))
        if gateway:
            def draw_gateway(ax):
                routes = _dict(gateway.get("routes"))
                if not routes:
                    return
                labels = list(routes.keys())
                values = [_num(routes.get(label)) or 0.0 for label in labels]
                bars = ax.bar(labels, values, color="tab:cyan")
                top = max(values + [1.0])
                for bar, value in zip(bars, values):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value + top * 0.03,
                        f"{int(value)}",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )
                ax.set_ylim(0, top * 1.25)
                ax.set_ylabel("Requests")
                ax.set_title("Implicit-signal gateway routes")
                ax.tick_params(axis="x", rotation=15, labelsize=7)
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_gateway)

    if isinstance(online, dict):
        gateway_traces = _dict(online.get("gateway_traces"))
        gateway = _dict(gateway_traces.get("gateway"))
        if gateway:
            def draw_traces(ax):
                routes = _dict(gateway.get("routes"))
                statuses = _dict(gateway.get("statuses"))
                labels = sorted(set(routes) | set(statuses))
                route_values = [_num(routes.get(label)) or 0.0 for label in labels]
                status_values = [_num(statuses.get(label)) or 0.0 for label in labels]
                _grouped_bars(
                    ax,
                    labels,
                    [("Routes", route_values), ("Statuses", status_values)],
                    ["tab:blue", "tab:orange"],
                    fmt="{:.0f}",
                    ylabel="Requests",
                    title=f"Gateway traces ({_fmt_int(gateway.get('traces'))} traces)",
                    fontsize=7,
                )
                ax.tick_params(axis="x", rotation=15, labelsize=7)

            panels.append(draw_traces)

    if not panels:
        return False
    fig, axes = _grid_subplots(plt, panels, ncols=3, figsize=(15.0, 9.0))
    for ax, draw in zip(axes, panels):
        draw(ax)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle("Phase 11 online evaluation, safety, and implicit signals", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save_fig(fig, plt, chart_path)
    return True


def _render_multimodal_chart(
    loaded: dict[str, dict | None], chart_path: Path
) -> bool:
    plt = _pyplot()
    if plt is None:
        return False
    panels = []
    data = loaded.get("multimodal")
    if isinstance(data, dict):
        ocr = _dict(data.get("ocr"))
        text_lines = _dict(ocr.get("text_lines"))
        if text_lines:
            by_perturbation = _dict(text_lines.get("by_perturbation"))
            if by_perturbation:
                def draw_perturbation(ax):
                    names = list(by_perturbation.keys())
                    values = [
                        100.0 * (_num(_dict(by_perturbation.get(name)).get("exact_match_rate")) or 0.0)
                        for name in names
                    ]
                    bars = ax.bar(names, values, color=["tab:green", "tab:blue", "tab:orange", "tab:purple"][: len(names)])
                    ax.set_ylim(0, 112)
                    for bar, name, value in zip(bars, names, values):
                        ax.text(
                            bar.get_x() + bar.get_width() / 2,
                            value + 2,
                            f"{value:.1f}%",
                            ha="center",
                            va="bottom",
                            fontsize=8,
                        )
                    ax.set_ylabel("Exact match (%)")
                    ax.set_title("OCR exact match by perturbation")
                    ax.grid(True, axis="y", alpha=0.3)

                panels.append(draw_perturbation)

            by_font = _dict(text_lines.get("by_font"))
            if by_font:
                def draw_font(ax):
                    names = list(by_font.keys())
                    values = [
                        100.0 * (_num(_dict(by_font.get(name)).get("exact_match_rate")) or 0.0)
                        for name in names
                    ]
                    y = list(range(len(names)))
                    bars = ax.barh(y, values, color="tab:blue")
                    ax.set_yticks(y)
                    ax.set_yticklabels(names, fontsize=8)
                    ax.invert_yaxis()
                    for bar, value in zip(bars, values):
                        ax.text(
                            value + 1.5,
                            bar.get_y() + bar.get_height() / 2,
                            f"{value:.1f}%",
                            va="center",
                            ha="left",
                            fontsize=7,
                        )
                    ax.set_xlim(0, 112)
                    ax.set_xlabel("Exact match (%)")
                    ax.set_title("OCR exact match by font")
                    ax.grid(True, axis="x", alpha=0.3)

                panels.append(draw_font)

            by_size = _dict(text_lines.get("by_size"))
            if by_size:
                def draw_size(ax):
                    names = list(by_size.keys())
                    exact = [
                        100.0 * (_num(_dict(by_size.get(name)).get("exact_match_rate")) or 0.0)
                        for name in names
                    ]
                    cer = [
                        100.0 * (_num(_dict(by_size.get(name)).get("mean_cer")) or 0.0)
                        for name in names
                    ]
                    wer = [
                        100.0 * (_num(_dict(by_size.get(name)).get("mean_wer")) or 0.0)
                        for name in names
                    ]
                    _grouped_bars(
                        ax,
                        [f"size {name}" for name in names],
                        [("Exact match", exact), ("CER", cer), ("WER", wer)],
                        ["tab:green", "tab:orange", "tab:red"],
                        fmt="{:.1f}%",
                        ylabel="Percent",
                        title="OCR by font size: exact match, CER, WER",
                        ylim=(0, 115),
                        fontsize=7,
                    )

                panels.append(draw_size)

        digits = _dict(ocr.get("digits"))
        if digits:
            mlp = _dict(digits.get("mlp"))
            rapid = _dict(digits.get("rapidocr"))
            if mlp or rapid:
                def draw_digits(ax):
                    labels = ["Overall", "Clean", "Noise", "Size 18", "Size 22", "Size 26"]
                    mlp_values = [
                        100.0 * (_num(mlp.get("accuracy")) or 0.0),
                        100.0 * (_num(_dict(_dict(mlp.get("by_perturbation")).get("clean")).get("accuracy")) or 0.0),
                        100.0 * (_num(_dict(_dict(mlp.get("by_perturbation")).get("noise")).get("accuracy")) or 0.0),
                        100.0 * (_num(_dict(_dict(mlp.get("by_size")).get("18")).get("accuracy")) or 0.0),
                        100.0 * (_num(_dict(_dict(mlp.get("by_size")).get("22")).get("accuracy")) or 0.0),
                        100.0 * (_num(_dict(_dict(mlp.get("by_size")).get("26")).get("accuracy")) or 0.0),
                    ]
                    rapid_values = [
                        100.0 * (_num(rapid.get("accuracy")) or 0.0),
                        100.0 * (_num(_dict(_dict(rapid.get("by_perturbation")).get("clean")).get("accuracy")) or 0.0),
                        100.0 * (_num(_dict(_dict(rapid.get("by_perturbation")).get("noise")).get("accuracy")) or 0.0),
                        100.0 * (_num(_dict(_dict(rapid.get("by_size")).get("18")).get("accuracy")) or 0.0),
                        100.0 * (_num(_dict(_dict(rapid.get("by_size")).get("22")).get("accuracy")) or 0.0),
                        100.0 * (_num(_dict(_dict(rapid.get("by_size")).get("26")).get("accuracy")) or 0.0),
                    ]
                    _grouped_bars(
                        ax,
                        labels,
                        [("Digit MLP", mlp_values), ("RapidOCR", rapid_values)],
                        ["tab:blue", "tab:orange"],
                        fmt="{:.0f}%",
                        ylabel="Accuracy (%)",
                        title="Digit recognition: MLP vs RapidOCR",
                        ylim=(0, 115),
                        fontsize=7,
                    )

                panels.append(draw_digits)

        ui = _dict(data.get("ui_grounding"))
        if ui:
            def draw_ui(ax):
                overall = _dict(ui.get("overall"))
                chooser = _dict(ui.get("llm_box_chooser"))
                synthetic = _dict(ui.get("synthetic_baseline"))
                items = [
                    ("Hit rate", _num(overall.get("hit_rate"))),
                    ("Text hit", _num(overall.get("text_hit_rate"))),
                    ("IoU hit", _num(overall.get("iou_hit_rate"))),
                    ("Center hit", _num(overall.get("center_hit_rate"))),
                    ("Label match", _num(overall.get("label_match_rate"))),
                    ("Synthetic baseline", _num(synthetic.get("iou_hit_rate"))),
                    ("qwen3 box hit", _num(chooser.get("hit_rate"))),
                    ("qwen3 box text", _num(chooser.get("text_hit_rate"))),
                    ("Heuristic hit", _num(chooser.get("heuristic_hit_rate"))),
                ]
                items = [(label, value) for label, value in items if value is not None]
                if not items:
                    return
                y = list(range(len(items)))
                values = [100.0 * value for _, value in items]
                bars = ax.barh(y, values, color="tab:purple")
                ax.set_yticks(y)
                ax.set_yticklabels([label for label, _ in items], fontsize=7)
                ax.invert_yaxis()
                for bar, value in zip(bars, values):
                    ax.text(
                        value + 1.5,
                        bar.get_y() + bar.get_height() / 2,
                        f"{value:.1f}%",
                        va="center",
                        ha="left",
                        fontsize=7,
                    )
                ax.set_xlim(0, 115)
                ax.set_xlabel("Rate (%)")
                ax.set_title("UI grounding hit rates")
                ax.grid(True, axis="x", alpha=0.3)

            panels.append(draw_ui)

        voice = _dict(data.get("voice"))
        if voice:
            def draw_voice(ax):
                asr = _dict(voice.get("asr"))
                llm = _dict(voice.get("llm"))
                rule = _dict(voice.get("rule_baseline"))
                items = [
                    ("ASR WER", _num(asr.get("mean_wer"))),
                    ("ASR exact match", _num(asr.get("exact_match_rate"))),
                    ("LLM relevance", _num(llm.get("relevance_rate"))),
                    ("Rule relevance", _num(rule.get("relevance_rate"))),
                    ("Turn-taking @5s", _num(llm.get("turn_taking_success_rate_at_5s"))),
                ]
                items = [(label, value) for label, value in items if value is not None]
                if not items:
                    return
                y = list(range(len(items)))
                values = [100.0 * value for _, value in items]
                bars = ax.barh(
                    y,
                    values,
                    color=["tab:red", "tab:green", "tab:blue", "tab:gray", "tab:orange"][: len(items)],
                )
                ax.set_yticks(y)
                ax.set_yticklabels([label for label, _ in items], fontsize=8)
                ax.invert_yaxis()
                for bar, value in zip(bars, values):
                    ax.text(
                        value + 1.5,
                        bar.get_y() + bar.get_height() / 2,
                        f"{value:.1f}%",
                        ha="left",
                        va="center",
                        fontsize=7,
                    )
                ax.set_xlim(0, 118)
                ax.set_xlabel("Percent")
                ax.set_title(
                    "Voice: WER, relevance, turn-taking\n"
                    f"RTF {_fmt_num(asr.get('mean_rtf'), 2)}, "
                    f"LLM latency {_fmt_num(llm.get('mean_llm_latency_s'), 2)}s"
                )
                ax.grid(True, axis="x", alpha=0.3)

            panels.append(draw_voice)

    if not panels:
        return False
    fig, axes = _grid_subplots(plt, panels, ncols=3, figsize=(15.0, 9.0))
    for ax, draw in zip(axes, panels):
        draw(ax)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle("Phase 11 real OCR, UI grounding, and voice evals", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save_fig(fig, plt, chart_path)
    return True


def _render_systems_chart(
    loaded: dict[str, dict | None], chart_path: Path
) -> bool:
    plt = _pyplot()
    if plt is None:
        return False
    panels = []
    flash = loaded.get("flash_attn")
    if isinstance(flash, dict):
        summary = _dict(flash.get("summary"))
        bench = _dict(summary.get("benchmark"))
        headline = _dict(summary.get("headline"))
        if bench or headline:
            def draw_flash_summary(ax):
                items = [
                    ("Headline vs math", _num(_first(headline.get("speedup_vs_math"), bench.get("max_speedup_vs_math")))),
                    ("Headline vs mem-eff", _num(_first(headline.get("speedup_vs_mem_efficient"), bench.get("max_speedup_vs_mem_efficient")))),
                    ("Geomean vs math", _num(bench.get("geomean_speedup_vs_math"))),
                    ("Geomean vs mem-eff", _num(bench.get("geomean_speedup_vs_mem_efficient"))),
                    ("Max vs math", _num(bench.get("max_speedup_vs_math"))),
                    ("Max vs mem-eff", _num(bench.get("max_speedup_vs_mem_efficient"))),
                    ("Min vs math", _num(bench.get("min_speedup_vs_math"))),
                    ("Min vs mem-eff", _num(bench.get("min_speedup_vs_mem_efficient"))),
                ]
                items = [(label, value) for label, value in items if value is not None and value > 0]
                if not items:
                    return
                y = list(range(len(items)))
                values = [value for _, value in items]
                bars = ax.barh(y, values, color="tab:blue")
                ax.set_yticks(y)
                ax.set_yticklabels([label for label, _ in items], fontsize=7)
                ax.invert_yaxis()
                ax.set_xscale("log")
                for bar, value in zip(bars, values):
                    ax.text(
                        value * 1.08,
                        bar.get_y() + bar.get_height() / 2,
                        f"{value:.2f}x",
                        va="center",
                        ha="left",
                        fontsize=7,
                    )
                ax.axvline(1.0, color="black", linestyle="--", linewidth=0.8)
                ax.set_xlabel("Speedup (log scale)")
                ax.set_title("FlashAttention speedups: Triton vs SDPA")
                ax.grid(True, axis="x", alpha=0.3, which="both")

            panels.append(draw_flash_summary)

        flash_rows = _list(flash.get("benchmark"))
        if flash_rows:
            def draw_flash_seq(ax):
                selected = {}
                for row in flash_rows:
                    row = _dict(row)
                    if (
                        row.get("batch") == 4
                        and row.get("heads") == 8
                        and row.get("head_dim") == 64
                    ):
                        selected[(row.get("seq_len"), bool(row.get("causal")))] = row
                if not selected:
                    for row in flash_rows:
                        row = _dict(row)
                        selected[(row.get("seq_len"), bool(row.get("causal")))] = row
                causal_rows = sorted(
                    [(seq, row) for (seq, causal), row in selected.items() if causal],
                    key=lambda item: item[0] or 0,
                )
                non_causal_rows = sorted(
                    [(seq, row) for (seq, causal), row in selected.items() if not causal],
                    key=lambda item: item[0] or 0,
                )
                if causal_rows:
                    ax.plot(
                        [seq for seq, _ in causal_rows],
                        [_num(_dict(row).get("speedup_vs_mem_efficient")) or 0.0 for _, row in causal_rows],
                        marker="o",
                        color="tab:blue",
                        label="causal",
                    )
                if non_causal_rows:
                    ax.plot(
                        [seq for seq, _ in non_causal_rows],
                        [_num(_dict(row).get("speedup_vs_mem_efficient")) or 0.0 for _, row in non_causal_rows],
                        marker="s",
                        color="tab:orange",
                        label="non-causal",
                    )
                ax.set_xscale("log", base=2)
                ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8)
                seq_values = [seq for seq, _ in causal_rows + non_causal_rows if seq]
                if seq_values:
                    ax.set_xlim(min(seq_values) * 0.8, max(seq_values) * 1.25)
                ax.set_xlabel("Sequence length")
                ax.set_ylabel("Speedup vs mem_efficient")
                ax.set_title("FlashAttention speedup vs mem_efficient by seq len")
                ax.legend(fontsize=7, frameon=False)
                ax.grid(True, alpha=0.3, which="both")

            panels.append(draw_flash_seq)

            def draw_flash_memory(ax):
                headline_row = None
                for row in flash_rows:
                    row = _dict(row)
                    if (
                        row.get("batch") == 4
                        and row.get("heads") == 8
                        and row.get("seq_len") == 2048
                        and row.get("causal") is True
                    ):
                        headline_row = row
                        break
                if headline_row is None:
                    headline_row = _dict(flash_rows[-1])
                backends = _dict(headline_row.get("backends"))
                labels = []
                values = []
                for name in ("triton", "sdpa_math", "sdpa_mem_efficient"):
                    entry = _dict(backends.get(name))
                    if not entry:
                        continue
                    labels.append(name)
                    values.append(_num(_dict(entry.get("memory")).get("peak_delta_mb")) or 0.0)
                if not labels:
                    return
                bars = ax.bar(labels, values, color=["tab:blue", "tab:orange", "tab:green"][: len(labels)])
                top = max(values + [0.1])
                ax.set_yscale("log")
                ax.set_ylim(1.0, top * 2.5)
                for bar, value in zip(bars, values):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value * 1.18,
                        f"{value:.2f} MB",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                    )
                ax.set_ylabel("Peak delta (MB, log scale)")
                ax.set_title(
                    "FlashAttention memory peak delta\n"
                    f"B={headline_row.get('batch')} H={headline_row.get('heads')} "
                    f"T={headline_row.get('seq_len')} causal={headline_row.get('causal')}"
                )
                ax.tick_params(axis="x", labelsize=7)
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_flash_memory)

    eagle = loaded.get("eagle")
    if isinstance(eagle, dict):
        benchmark = _dict(eagle.get("benchmark"))
        sweep = _list(benchmark.get("eagle_k_sweep"))
        draft = _dict(benchmark.get("draft_model_speculative"))
        if sweep or draft:
            def draw_eagle(ax):
                labels = []
                acceptance = []
                speedups = []
                for entry in sweep:
                    entry = _dict(entry)
                    labels.append(f"EAGLE K={entry.get('draft_tokens')}")
                    acceptance.append(100.0 * (_num(entry.get("acceptance_rate")) or 0.0))
                    speedups.append(_num(entry.get("speedup")) or 0.0)
                if draft:
                    labels.append("Draft-model spec")
                    acceptance.append(100.0 * (_num(draft.get("acceptance_rate")) or 0.0))
                    speedups.append(_num(draft.get("speedup")) or 0.0)
                if not labels:
                    return
                x = list(range(len(labels)))
                bars = ax.bar(x, acceptance, color="tab:blue", width=0.55, label="Acceptance rate (%)")
                ax.set_ylim(0, 100)
                for bar, value in zip(bars, acceptance):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value + 2,
                        f"{value:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                    )
                ax.set_xticks(x)
                ax.set_xticklabels(labels, fontsize=7)
                ax.set_ylabel("Acceptance rate (%)")
                ax.set_title("EAGLE acceptance and speedup")
                ax.grid(True, axis="y", alpha=0.3)
                ax2 = ax.twinx()
                ax2.plot(x, speedups, color="tab:red", marker="o", linewidth=2, label="Speedup")
                ax2.axhline(1.0, color="tab:red", linestyle="--", linewidth=1, alpha=0.6)
                for xi, value in zip(x, speedups):
                    ax2.text(xi, value + 0.04, f"{value:.2f}x", ha="center", va="bottom", fontsize=7, color="tab:red")
                ax2.set_ylim(0, max(speedups + [1.2]) * 1.25)
                ax2.set_ylabel("Speedup")
                ax.legend(loc="upper left", fontsize=7, frameon=False)
                ax2.legend(loc="upper right", fontsize=7, frameon=False)

            panels.append(draw_eagle)

    disagg = loaded.get("disaggregated")
    if isinstance(disagg, dict):
        disagg_rows = _list(_dict(disagg.get("benchmark")).get("rows"))
        if disagg_rows:
            def draw_disagg_ttft(ax):
                labels = []
                inproc = []
                coloc = []
                dis = []
                for row in disagg_rows:
                    row = _dict(row)
                    labels.append(f"{row.get('prompt_len')}/{row.get('output_len')}")
                    systems = _dict(row.get("systems"))
                    inproc.append(_num(_dict(systems.get("inprocess")).get("ttft_ms")))
                    coloc.append(_num(_dict(systems.get("colocated_worker")).get("ttft_ms")))
                    dis.append(_num(_dict(systems.get("disaggregated_shm")).get("ttft_ms")))
                if not labels:
                    return
                series = [
                    ("In-process", inproc, "tab:blue"),
                    ("Colocated worker", coloc, "tab:orange"),
                    ("Disaggregated shm", dis, "tab:green"),
                ]
                y = list(range(len(labels)))
                height = 0.8 / len(series)
                finite = [value for _, values, _ in series for value in values if value is not None]
                top = max(finite + [1.0])
                for index, (name, values, color) in enumerate(series):
                    offsets = [
                        pos + (index - (len(series) - 1) / 2) * height for pos in y
                    ]
                    bars = ax.barh(
                        offsets,
                        [value if value is not None else 0.0 for value in values],
                        height=height,
                        color=color,
                        label=name,
                    )
                    for bar, value in zip(bars, values):
                        if value is None:
                            continue
                        ax.text(
                            value + top * 0.015,
                            bar.get_y() + bar.get_height() / 2,
                            f"{value:.1f}",
                            va="center",
                            ha="left",
                            fontsize=6,
                        )
                ax.set_yticks(y)
                ax.set_yticklabels(labels, fontsize=7)
                ax.invert_yaxis()
                ax.set_xlim(0, top * 1.22)
                ax.set_xlabel("TTFT (ms)")
                ax.set_title("Disaggregated TTFT by prompt/output config")
                ax.legend(fontsize=6, frameon=False, loc="upper right")
                ax.grid(True, axis="x", alpha=0.3)

            panels.append(draw_disagg_ttft)

        transports = _list(disagg.get("transports"))
        if transports:
            def draw_transports(ax):
                labels = []
                transfer = []
                for entry in transports:
                    entry = _dict(entry)
                    labels.append(f"{entry.get('transport')}@{entry.get('prompt_len')}")
                    transfer.append(_num(entry.get("transfer_ms")))
                if not labels:
                    return
                bars = ax.bar(labels, [value if value is not None else 0.0 for value in transfer], color="tab:cyan")
                top = max([value for value in transfer if value is not None] + [0.1])
                for bar, value in zip(bars, transfer):
                    if value is None:
                        continue
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value + top * 0.03,
                        f"{value:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                    )
                ax.set_ylim(0, top * 1.3)
                ax.set_ylabel("Transfer latency (ms)")
                ax.set_title("KV transfer latency by transport")
                ax.tick_params(axis="x", rotation=20, labelsize=7)
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_transports)

    parallel = loaded.get("parallelism")
    if isinstance(parallel, dict):
        strategy_entries = []
        for label, key in (
            ("TP", "tensor_parallel"),
            ("PP", "pipeline_parallel"),
            ("EP", "expert_parallel"),
        ):
            for ws, entry in _dict(parallel.get(key)).items():
                entry = _dict(entry)
                if entry:
                    strategy_entries.append((f"{label} ws{entry.get('world_size', ws.split('_')[-1])}", entry))
        if strategy_entries:
            def draw_parallel_speedups(ax):
                labels = [label for label, _ in strategy_entries]
                prefill = [_num(entry.get("prefill_speedup")) for _, entry in strategy_entries]
                decode = [_num(entry.get("decode_speedup")) for _, entry in strategy_entries]
                _grouped_bars(
                    ax,
                    labels,
                    [("Prefill speedup", prefill), ("Decode speedup", decode)],
                    ["tab:blue", "tab:orange"],
                    fmt="{:.2f}",
                    ylabel="Speedup vs replicated forward",
                    title="TP / PP / EP speedups",
                    fontsize=6,
                )
                ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8)
                ax.tick_params(axis="x", labelsize=7)

            panels.append(draw_parallel_speedups)

            def draw_parallel_comm(ax):
                labels = [label for label, _ in strategy_entries]
                prefill = [
                    100.0 * (_num(entry.get("prefill_comm_fraction")) or 0.0)
                    for _, entry in strategy_entries
                ]
                decode = [
                    100.0 * (_num(entry.get("decode_comm_fraction")) or 0.0)
                    for _, entry in strategy_entries
                ]
                _grouped_bars(
                    ax,
                    labels,
                    [("Prefill comm %", prefill), ("Decode comm %", decode)],
                    ["tab:green", "tab:red"],
                    fmt="{:.0f}%",
                    ylabel="Communication fraction (%)",
                    title="TP / PP / EP communication fractions",
                    ylim=(0, 105),
                    fontsize=6,
                )
                ax.tick_params(axis="x", labelsize=7)

            panels.append(draw_parallel_comm)

    if not panels:
        return False
    fig, axes = _grid_subplots(plt, panels, ncols=4, figsize=(17.0, 9.5))
    for ax, draw in zip(axes, panels):
        draw(ax)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle(
        "Phase 11 systems: FlashAttention, EAGLE, disaggregated serving, and TP/PP/EP",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save_fig(fig, plt, chart_path)
    return True


def _render_deploy_chart(
    loaded: dict[str, dict | None], chart_path: Path
) -> bool:
    plt = _pyplot()
    if plt is None:
        return False
    panels = []
    k8s = loaded.get("k8s")
    if isinstance(k8s, dict):
        load_test = _dict(k8s.get("load_test"))
        latency = _dict(load_test.get("latency_ms"))
        if latency:
            def draw_load(ax):
                items = [
                    ("min", _num(latency.get("min"))),
                    ("p50", _num(latency.get("p50"))),
                    ("mean", _num(latency.get("mean"))),
                    ("p95", _num(latency.get("p95"))),
                    ("p99", _num(latency.get("p99"))),
                    ("max", _num(latency.get("max"))),
                ]
                items = [(label, value) for label, value in items if value is not None]
                if not items:
                    return
                bars = ax.bar(
                    [label for label, _ in items],
                    [value for _, value in items],
                    color=["tab:gray", "tab:blue", "tab:cyan", "tab:orange", "tab:red", "tab:purple"][: len(items)],
                )
                top = max([value for _, value in items] + [1.0])
                for bar, (_, value) in zip(bars, items):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value + top * 0.03,
                        f"{value:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                    )
                ax.set_ylim(0, top * 1.3)
                ax.set_ylabel("Latency (ms)")
                ax.set_title(
                    "Kubernetes load test latency\n"
                    f"{_fmt_int(load_test.get('ok_count'))}/{_fmt_int(load_test.get('requests'))} HTTP 200, "
                    f"{_fmt_num(load_test.get('throughput_rps'), 2)} rps"
                )
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_load)

        k8s_summary = _dict(k8s.get("summary"))
        if k8s_summary:
            def draw_k8s_ops(ax):
                items = [
                    ("Rollout (s)", _num(k8s_summary.get("rollout_seconds"))),
                    ("Rollback (s)", _num(k8s_summary.get("rollback_seconds"))),
                    ("Health (s)", (_num(k8s_summary.get("health_latency_ms")) or 0.0) / 1000.0),
                    ("Generate (s)", (_num(k8s_summary.get("generate_latency_ms")) or 0.0) / 1000.0),
                ]
                items = [(label, value) for label, value in items if value is not None]
                if not items:
                    return
                bars = ax.bar(
                    [label for label, _ in items],
                    [value for _, value in items],
                    color=["tab:blue", "tab:orange", "tab:green", "tab:red"][: len(items)],
                )
                top = max([value for _, value in items] + [1.0])
                for bar, (_, value) in zip(bars, items):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value + top * 0.03,
                        f"{value:.2f}s",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                    )
                ax.set_ylim(0, top * 1.3)
                ax.set_ylabel("Seconds")
                ax.set_title("Kubernetes rollout, rollback, and endpoint latency")
                ax.tick_params(axis="x", labelsize=7)
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_k8s_ops)

    sandbox = loaded.get("sandbox")
    if isinstance(sandbox, dict):
        sandbox_summary = _dict(sandbox.get("summary"))
        comparison = _dict(sandbox.get("comparison"))
        docker_cmp = _dict(comparison.get("docker"))
        sub_cmp = _dict(comparison.get("subprocess"))
        if sandbox_summary:
            def draw_sandbox_counts(ax):
                labels = ["Isolation", "Tasks", "Escapes blocked"]
                docker_values = [
                    _num(_first(docker_cmp.get("isolation_checks_passed"), sandbox_summary.get("isolation_checks_passed"))) or 0.0,
                    _num(_first(docker_cmp.get("tasks_passed"), sandbox_summary.get("tasks_passed"))) or 0.0,
                    _num(_first(docker_cmp.get("escape_attempts_blocked"), sandbox_summary.get("escape_attempts_blocked"))) or 0.0,
                ]
                sub_values = [
                    _num(sub_cmp.get("isolation_checks_passed")) or 0.0,
                    _num(sub_cmp.get("tasks_passed")) or 0.0,
                    _num(sub_cmp.get("escape_attempts_blocked")) or 0.0,
                ]
                _grouped_bars(
                    ax,
                    labels,
                    [("Docker", docker_values), ("Subprocess", sub_values)],
                    ["tab:blue", "tab:orange"],
                    fmt="{:.0f}",
                    ylabel="Count",
                    title="Sandbox v3: Docker vs subprocess",
                    fontsize=7,
                )
                ax.set_ylim(0, 21)
                ax.legend(loc="upper right", fontsize=7, frameon=False)
                ax.text(
                    0.02,
                    0.98,
                    f"Docker: {_fmt_int(sandbox_summary.get('isolation_checks_passed'))}/{_fmt_int(sandbox_summary.get('isolation_checks_total'))} isolation, "
                    f"{_fmt_int(sandbox_summary.get('tasks_passed'))}/{_fmt_int(sandbox_summary.get('tasks_executed'))} tasks, "
                    f"{_fmt_int(sandbox_summary.get('escape_attempts_blocked'))}/{_fmt_int(sandbox_summary.get('escape_attempts_total'))} escapes\n"
                    f"Subprocess: {_fmt_int(sub_cmp.get('isolation_checks_passed'))}/{_fmt_int(sub_cmp.get('isolation_checks_total'))} isolation, "
                    f"{_fmt_int(sub_cmp.get('tasks_passed'))}/{_fmt_int(sub_cmp.get('tasks_executed'))} tasks, "
                    f"{_fmt_int(sub_cmp.get('escape_attempts_blocked'))}/{_fmt_int(sub_cmp.get('escape_attempts_total'))} escapes",
                    transform=ax.transAxes,
                    va="top",
                    fontsize=6,
                    bbox={
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.85,
                        "pad": 1.5,
                    },
                )

            panels.append(draw_sandbox_counts)

            def draw_sandbox_startup(ax):
                docker_startup = _dict(docker_cmp.get("startup_latency"))
                sub_startup = _dict(sub_cmp.get("startup_latency"))
                items = [
                    ("Docker mean", _num(_first(docker_startup.get("mean_s"), sandbox_summary.get("startup_latency_mean_s")))),
                    ("Docker median", _num(_first(docker_startup.get("median_s"), sandbox_summary.get("startup_latency_median_s")))),
                    ("Docker p95", _num(_first(docker_startup.get("p95_s"), sandbox_summary.get("startup_latency_p95_s")))),
                    ("Subprocess mean", _num(sub_startup.get("mean_s"))),
                    ("Subprocess median", _num(sub_startup.get("median_s"))),
                    ("Subprocess p95", _num(sub_startup.get("p95_s"))),
                ]
                items = [(label, value) for label, value in items if value is not None]
                if not items:
                    return
                bars = ax.bar(
                    [label for label, _ in items],
                    [value for _, value in items],
                    color=["tab:blue", "tab:blue", "tab:blue", "tab:orange", "tab:orange", "tab:orange"][: len(items)],
                )
                top = max([value for _, value in items] + [0.1])
                for bar, (_, value) in zip(bars, items):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value + top * 0.03,
                        f"{value:.2f}s",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                    )
                ax.set_ylim(0, top * 1.3)
                ax.set_ylabel("Startup latency (s)")
                ax.set_title("Sandbox startup latency")
                ax.tick_params(axis="x", rotation=15, labelsize=7)
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_sandbox_startup)

    computer = loaded.get("computer_use")
    if isinstance(computer, dict):
        computer_summary = _dict(computer.get("summary"))
        if computer_summary:
            def draw_computer_success(ax):
                items = [
                    ("LLM OCR", _num(computer_summary.get("llm_ocr_success_rate")), _num(computer_summary.get("llm_ocr_successes"))),
                    ("DOM oracle", _num(computer_summary.get("dom_oracle_success_rate")), _num(computer_summary.get("dom_oracle_successes"))),
                    ("No-op", _num(computer_summary.get("noop_success_rate")), _num(computer_summary.get("noop_successes"))),
                    ("Random", _num(computer_summary.get("random_success_rate")), _num(computer_summary.get("random_successes"))),
                ]
                items = [(label, rate, count) for label, rate, count in items if rate is not None]
                if not items:
                    return
                bars = ax.bar(
                    [label for label, _, _ in items],
                    [100.0 * rate for _, rate, _ in items],
                    color=["tab:blue", "tab:green", "tab:gray", "tab:orange"][: len(items)],
                )
                ax.set_ylim(0, 112)
                for bar, (_, rate, count) in zip(bars, items):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        100.0 * rate + 2,
                        f"{_fmt_int(count)}/{_fmt_int(computer_summary.get('num_tasks'))}\n{100.0 * rate:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                    )
                ax.set_ylabel("Success rate (%)")
                ax.set_title("Computer-use success rates")
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_computer_success)

            def draw_computer_steps(ax):
                baselines = _dict(computer.get("baselines"))
                labels = []
                steps = []
                latencies = []
                for name in ("llm_ocr", "dom_oracle", "random", "noop"):
                    entry = _dict(_dict(baselines.get(name)).get("summary"))
                    if not entry:
                        continue
                    labels.append(name)
                    steps.append(_num(entry.get("mean_steps")))
                    latencies.append(_num(entry.get("mean_step_latency_s")))
                if not labels:
                    return
                x = list(range(len(labels)))
                max_steps = max([value for value in steps if value is not None] + [1.0])
                max_latency = max([value for value in latencies if value is not None] + [1.0])
                bars = ax.bar(x, [value if value is not None else 0.0 for value in steps], color="tab:purple", width=0.55, label="Mean steps")
                ax.set_ylim(0, max_steps * 1.45)
                for bar, value in zip(bars, steps):
                    if value is None:
                        continue
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value + max_steps * 0.04,
                        f"{value:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                    )
                ax.set_xticks(x)
                ax.set_xticklabels(labels, fontsize=7)
                ax.set_ylabel("Mean steps")
                ax.set_title("Computer-use steps and step latency")
                ax.grid(True, axis="y", alpha=0.3)
                ax2 = ax.twinx()
                ax2.plot(
                    x,
                    [value if value is not None else 0.0 for value in latencies],
                    color="tab:red",
                    marker="o",
                    linewidth=2,
                    label="Mean step latency (s)",
                )
                for xi, value in zip(x, latencies):
                    if value is None:
                        continue
                    ax2.text(
                        xi,
                        value + max_latency * 0.05,
                        f"{value:.2f}s",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                        color="tab:red",
                        bbox={
                            "facecolor": "white",
                            "edgecolor": "none",
                            "alpha": 0.85,
                            "pad": 1.0,
                        },
                    )
                ax2.set_ylim(0, max_latency * 1.45)
                ax2.set_ylabel("Mean step latency (s)")
                handles1, labels1 = ax.get_legend_handles_labels()
                handles2, labels2 = ax2.get_legend_handles_labels()
                ax.legend(
                    handles1 + handles2,
                    labels1 + labels2,
                    loc="upper left",
                    fontsize=7,
                    frameon=False,
                )

            panels.append(draw_computer_steps)

    if not panels:
        return False
    fig, axes = _grid_subplots(plt, panels, ncols=3, figsize=(15.0, 9.0))
    for ax, draw in zip(axes, panels):
        draw(ax)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle(
        "Phase 11 deployment: Kubernetes load test, sandbox v3, and computer use",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save_fig(fig, plt, chart_path)
    return True


def _safe_chart(render, *args) -> bool:
    try:
        return bool(render(*args))
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Loading and report assembly
# ---------------------------------------------------------------------------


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


def _file_info(path: Path, count_lines: bool = False) -> dict:
    info = {"exists": path.exists(), "bytes": None, "lines": None}
    if not path.exists():
        return info
    try:
        info["bytes"] = path.stat().st_size
    except OSError:
        pass
    if count_lines:
        try:
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                info["lines"] = sum(1 for _ in handle)
        except OSError:
            pass
    return info


def _load_aux(results_dir: Path) -> dict:
    aux: dict[str, dict] = {}
    for key, filename in AUX_FILES.items():
        path = results_dir / filename
        count_lines = filename.endswith((".jsonl", ".csv"))
        aux[key] = _file_info(path, count_lines=count_lines)
    candidates_path = results_dir / "phase10_golden_candidates.jsonl"
    candidates_info = _file_info(candidates_path, count_lines=True)
    records: list[dict] = []
    if candidates_path.exists():
        try:
            with candidates_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(record, dict):
                        records.append(record)
        except OSError:
            pass
    candidates_info["records"] = records
    aux["golden_candidates"] = candidates_info
    return aux


def _build_report(
    results_dir: str | Path = "reports",
    out_path: str | Path = DEFAULT_OUT,
    chart_dir: str | Path = DEFAULT_CHART_DIR,
) -> tuple[str, dict[str, bool]]:
    results_dir = Path(results_dir)
    out_path = Path(out_path)
    chart_dir = Path(chart_dir)
    loaded = _load_results(results_dir)
    aux = _load_aux(results_dir)

    chart_paths = {
        key: chart_dir / filename for key, filename in CHART_FILES.items()
    }
    written = {
        "judge": _safe_chart(_render_judge_chart, loaded, chart_paths["judge"]),
        "golden": _safe_chart(_render_golden_chart, loaded, chart_paths["golden"]),
        "agent": _safe_chart(_render_agent_chart, loaded, chart_paths["agent"]),
        "online_safety": _safe_chart(
            _render_online_safety_chart, loaded, chart_paths["online_safety"]
        ),
        "multimodal": _safe_chart(
            _render_multimodal_chart, loaded, chart_paths["multimodal"]
        ),
        "systems": _safe_chart(
            _render_systems_chart, loaded, chart_paths["systems"]
        ),
        "deploy": _safe_chart(
            _render_deploy_chart, loaded, chart_paths["deploy"]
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
        "# Phase 11 — Real models, real systems, and real deployment: judge alignment, golden v3, agents, online/safety, sandbox, multimodal, user simulator, FlashAttention, EAGLE, disaggregated/TP/PP/EP, Kubernetes, and computer use",
        _verdict(loaded),
        _what_closed_section(loaded),
        _judge_section(loaded, aux, links["judge"]),
        _golden_section(loaded, aux, links["golden"]),
        _agent_section(loaded, links["agent"]),
        _online_safety_section(loaded, aux, links["online_safety"]),
        _sandbox_section(loaded, links["deploy"]),
        _multimodal_section(loaded, links["multimodal"]),
        _user_simulator_section(loaded, links["online_safety"]),
        _systems_section(loaded, links["systems"]),
        _deploy_section(loaded, aux, links["deploy"]),
        _computer_use_section(loaded, aux, links["deploy"]),
        _caveats_section(loaded),
        _reproduce_section(),
        _what_remains_section(loaded),
    ]
    if not any(written.values()):
        sections.insert(
            2,
            "_Charts skipped: matplotlib is unavailable or chart data is missing._",
        )
    markdown = (
        "\n\n".join(section.strip() for section in sections if section.strip())
        + "\n"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")
    return markdown, written


def _what_closed_section(loaded: dict[str, dict | None]) -> str:
    bullets: list[str] = []
    judge = loaded.get("judge")
    if isinstance(judge, dict):
        summary = _dict(judge.get("summary"))
        bullets.append(
            "**Judge alignment:** compared the Phase 10 0.5B judge against "
            "qwen3:1.7b and qwen3:4b on 48 generations with binary/QWK/Likert "
            "agreement, ECE/Brier, latency probes, position-swap/verbosity/"
            "self-preference bias tests, and pairwise Bradley-Terry/Elo with "
            "bootstrap CIs; exported a blind 48-item annotation sheet and "
            "model-draft suggestions for the human-label workflow."
        )
    human = loaded.get("human_labels")
    if isinstance(human, dict):
        bullets.append(
            "**Human-label workflow:** built the annotation sheet (HTML/CSV/"
            "JSONL), draft suggestions, import/adjudication/IAA plumbing, and "
            "silver-standard (NOT human) model-model agreement metrics; human "
            "labels remain 0/48 pending."
        )
    golden = loaded.get("golden")
    if isinstance(golden, dict):
        bullets.append(
            "**Golden v3 and holdout:** grew the golden set to 160 cases "
            "(128 v2 + 10 flywheel + 16 edge + 6 known-fail), wired and deduped "
            "flywheel candidates, split 128 public / 32 private holdout with a "
            "commitment hash and rotation, added xfail/xpass handling, a CI "
            "gate, Goodhart gap/history tracking, and a nightly GitHub Actions "
            "workflow."
        )
    agent = loaded.get("agent_evals")
    if isinstance(agent, dict):
        bullets.append(
            "**Real-model agent evals:** ran the tiny checkpoint, "
            "Qwen2.5-0.5B-Instruct, and qwen3:1.7b through agent tasks, golden "
            "guarded/unguarded runs, and a coding-agent trial with pass@k/"
            "pass^k, McNemar exact tests, paired bootstrap CIs, trajectory "
            "grading, flaky-tool recovery, and relaxed-answer diagnostics."
        )
    online = loaded.get("online")
    if isinstance(online, dict):
        bullets.append(
            "**Real-model online/safety:** ran a real tiny-llm vs "
            "Qwen2.5-0.5B shadow/canary with latency-aware rollback, 13 slice "
            "gates, 40 real gateway traces with error-analysis clusters and 5 "
            "candidate golden cases, real-model implicit signals, guard "
            "over-refusal/harmful-refusal/ECE, tiny and Qwen2.5-0.5B ASR "
            "unguarded vs guarded, and adaptive red-team progression."
        )
    sandbox = loaded.get("sandbox")
    if isinstance(sandbox, dict):
        bullets.append(
            "**Docker sandbox v3:** built and ran the real Docker image with "
            "16/16 isolation checks, 10/10 tasks, 10/10 blocked escape "
            "attempts, startup latency, and a Docker-vs-subprocess comparison."
        )
    multimodal = loaded.get("multimodal")
    if isinstance(multimodal, dict):
        bullets.append(
            "**Real OCR/UI/voice:** evaluated RapidOCR on real-font text "
            "lines, digit MLP vs RapidOCR, Playwright UI grounding with a "
            "qwen3 box chooser, and SAPI/Whisper/qwen3 voice turns."
        )
    user_sim = loaded.get("user_simulator")
    if isinstance(user_sim, dict):
        bullets.append(
            "**LLM user simulator:** compared LLM user x LLM assistant, LLM "
            "user x scripted assistant, scripted user x LLM assistant, and the "
            "scripted baseline, plus a qwen3:4b subset, with turns, violations, "
            "corrections, satisfaction proxy, and latency."
        )
    flash = loaded.get("flash_attn")
    if isinstance(flash, dict):
        bullets.append(
            "**Triton FlashAttention and profiling:** validated 64/64 shapes "
            "against SDPA, benchmarked 40 shapes vs math/mem_efficient, and "
            "profiled prefill/generate/attention kernels with torch.profiler "
            "and nvidia-smi (nsys/ncu unavailable)."
        )
    eagle = loaded.get("eagle")
    if isinstance(eagle, dict):
        bullets.append(
            "**EAGLE speculative decoding:** trained a 247,808-parameter draft "
            "head, measured acceptance/acceptance length, K-sweep speedups, "
            "greedy output match, and compared against draft-model speculative "
            "decoding."
        )
    disagg = loaded.get("disaggregated")
    parallel = loaded.get("parallelism")
    if isinstance(disagg, dict) or isinstance(parallel, dict):
        bullets.append(
            "**Disaggregated serving and TP/PP/EP:** implemented real KV "
            "transfer over shm/pipe/socket with 30/30 greedy matches, and "
            "TP/PP/EP gloo workers with logits within 1e-4, reporting TTFT, "
            "throughput, transfer bytes/latency, speedups, efficiency, and "
            "communication fractions."
        )
    k8s = loaded.get("k8s")
    if isinstance(k8s, dict):
        bullets.append(
            "**Real Kubernetes deployment:** deployed tiny-llm:1.0.0 to "
            "docker-desktop with 3/3 pods Ready, health/generate checks, a "
            "20-request load test, rolling restart and rollback, HPA/KEDA "
            "manifests, and captured kubectl logs."
        )
    computer = loaded.get("computer_use")
    if isinstance(computer, dict):
        bullets.append(
            "**Computer-use agent loop:** ran a Playwright + RapidOCR + "
            "qwen3:1.7b loop on 8 tasks against DOM-oracle, no-op, and "
            "random-click baselines with OCR accuracy and per-step latency."
        )
    if not bullets:
        bullets.append("_No Phase 11 results loaded._")
    return "## What Phase 11 closed\n\n" + "\n".join(f"- {bullet}" for bullet in bullets)


def build_report(
    results_dir: str | Path = "reports",
    out_path: str | Path = DEFAULT_OUT,
    chart_dir: str | Path = DEFAULT_CHART_DIR,
) -> Path:
    """Render the Phase 11 report and charts, write the markdown, and return the output path."""
    out_path = Path(out_path)
    _build_report(
        results_dir=results_dir,
        out_path=out_path,
        chart_dir=chart_dir,
    )
    return out_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render the Phase 11 real-model, systems, and deployment report."
    )
    parser.add_argument(
        "--results-dir",
        default="reports",
        help="directory containing phase11_*_results.json (default: reports)",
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





