"""Render the Phase 10 evals-engineering report and charts.

The report reads the 16 JSON files produced by the Phase 10 modules
(``tiny_llm.judge_v2``, ``tiny_llm.pairwise``, ``tiny_llm.golden_v2``,
``tiny_llm.dataset_versioning``, ``tiny_llm.slices``,
``tiny_llm.agent_evals``, ``tiny_llm.error_analysis``,
``tiny_llm.implicit_signals``, ``tiny_llm.online_eval``,
``tiny_llm.safety_v2``, ``tiny_llm.sandbox_v2``,
``tiny_llm.user_simulator``, ``tiny_llm.multimodal_eval``,
``tiny_llm.long_context_v2``, ``tiny_llm.memory_eval``, and
``tiny_llm.eval_harness``) and renders a markdown summary covering the
judge loop, golden set v2 and dataset versioning, agent metrics,
error-analysis flywheel, online/slice/safety evaluation, sandbox/user
simulator/multimodal/long-context/memory evals, and the eval harness,
plus six matplotlib charts.

Missing or malformed result files render "not run" placeholders instead of
failing, and charts whose data is missing are skipped.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

RESULTS_FILES = {
    "judge": "phase10_judge_results.json",
    "pairwise": "phase10_pairwise_results.json",
    "golden": "phase10_golden_results.json",
    "dataset": "phase10_dataset_results.json",
    "slices": "phase10_slices_results.json",
    "agent_evals": "phase10_agent_evals_results.json",
    "error_analysis": "phase10_error_analysis_results.json",
    "implicit_signals": "phase10_implicit_signals_results.json",
    "online": "phase10_online_results.json",
    "safety": "phase10_safety_results.json",
    "sandbox": "phase10_sandbox_results.json",
    "user_simulator": "phase10_user_simulator_results.json",
    "multimodal": "phase10_multimodal_results.json",
    "long_context": "phase10_long_context_results.json",
    "memory_eval": "phase10_memory_eval_results.json",
    "harness": "phase10_harness_results.json",
}
DEFAULT_OUT = "reports/phase10.md"
DEFAULT_CHART_DIR = "reports"
CHART_FILES = {
    "judge": "phase10_judge.png",
    "golden": "phase10_golden.png",
    "agent": "phase10_agent.png",
    "flywheel": "phase10_flywheel.png",
    "safety": "phase10_safety.png",
    "evals": "phase10_evals.png",
}
REPRODUCE_MODULES = (
    "judge_v2",
    "pairwise",
    "golden_v2",
    "dataset_versioning",
    "slices",
    "agent_evals",
    "error_analysis",
    "implicit_signals",
    "online_eval",
    "safety_v2",
    "sandbox_v2",
    "user_simulator",
    "multimodal_eval",
    "long_context_v2",
    "memory_eval",
    "eval_harness",
)
CAVEAT_LABELS = (
    ("judge", "Judge v2"),
    ("pairwise", "Pairwise / Bradley-Terry / Elo"),
    ("golden", "Golden set v2"),
    ("dataset", "Dataset versioning"),
    ("slices", "Slice gates"),
    ("agent_evals", "Agent evals"),
    ("error_analysis", "Error-analysis flywheel"),
    ("implicit_signals", "Implicit production signals"),
    ("online", "Online evaluation"),
    ("safety", "Safety v2"),
    ("sandbox", "Sandbox v2"),
    ("user_simulator", "User simulator"),
    ("multimodal", "Multimodal eval"),
    ("long_context", "Long-context v2"),
    ("memory_eval", "Memory eval"),
    ("harness", "Eval harness"),
)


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


def _fmt_list(value, limit: int = 8) -> str:
    if isinstance(value, list):
        items = [str(item) for item in value[:limit]]
        if len(value) > limit:
            items.append("…")
        return ", ".join(items) if items else "—"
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


def _pairwise_systems(pairwise: dict) -> list[str]:
    config = _dict(pairwise.get("config"))
    systems = [str(item) for item in _list(config.get("systems"))]
    if systems:
        return systems
    summary = _dict(pairwise.get("summary"))
    for key in (
        "bt_ratings",
        "elo_ratings",
        "rubric_bt_ratings",
        "local_pointwise_means",
    ):
        mapping = _dict(summary.get(key))
        if mapping:
            return [str(name) for name in mapping.keys()]
    return []


# ---------------------------------------------------------------------------
# Verdict helpers
# ---------------------------------------------------------------------------


def _verdict_judge(loaded: dict[str, dict | None]) -> str:
    judge = loaded.get("judge")
    pairwise = loaded.get("pairwise")
    if not isinstance(judge, dict) and not isinstance(pairwise, dict):
        return "Judge: not run."
    pieces: list[str] = []
    if isinstance(judge, dict):
        summary = _dict(judge.get("summary"))
        if summary:
            text = (
                f"CoT judge scored {_fmt_int(summary.get('n_generations'))} "
                f"generations (mean {_fmt_num(summary.get('local_mean_score'), 2)}/5, "
                f"pass rate {_fmt_pct(summary.get('local_pass_rate'))}); "
                f"binary kappa vs binary rubric "
                f"{_fmt_num(summary.get('binary_kappa_vs_binary_rubric'), 2)}, "
                f"quadratic-weighted kappa vs phase-8 rubric "
                f"{_fmt_num(summary.get('quadratic_weighted_kappa_vs_phase8_rubric'), 2)}; "
                f"position-swap consistency "
                f"{_fmt_pct(summary.get('position_swap_consistency'))}, "
                f"verbosity bias {_fmt_pct(summary.get('verbosity_bias_rate'))}, "
                f"self-preference {_fmt_pct(summary.get('self_preference_rate'))}; "
                f"human labels {_md_cell(summary.get('human_labels_status'))}"
            )
            pieces.append(text)
        elif _verdict_line(judge):
            pieces.append(_verdict_piece(judge))
        else:
            pieces.append("judge v2 summary not recorded")
    if isinstance(pairwise, dict):
        summary = _dict(pairwise.get("summary"))
        if summary:
            text = (
                f"pairwise BT ranks {_md_cell(summary.get('bt_top_system'))} first "
                f"(position-swap consistency "
                f"{_fmt_pct(summary.get('position_swap_consistency'))}, "
                f"{_fmt_int(summary.get('parse_errors'))} parse errors); "
                f"rubric pairwise ranks {_md_cell(summary.get('rubric_top_system'))} first; "
                f"local pointwise Likert ranks "
                f"{_md_cell(summary.get('local_pointwise_top_system'))} first"
            )
            pieces.append(text)
        elif _verdict_line(pairwise):
            pieces.append(_verdict_piece(pairwise))
    if not pieces:
        return "Judge: no data recorded."
    return "Judge: " + "; ".join(pieces) + "."


def _verdict_golden(loaded: dict[str, dict | None]) -> str:
    golden = loaded.get("golden")
    dataset = loaded.get("dataset")
    slices = loaded.get("slices")
    if not any(isinstance(item, dict) for item in (golden, dataset, slices)):
        return "Golden: not run."
    pieces: list[str] = []
    if isinstance(dataset, dict):
        summary = _dict(dataset.get("summary"))
        if summary:
            splits = _dict(summary.get("splits"))
            text = (
                f"dataset golden v2: {_fmt_int(summary.get('num_records'))} records "
                f"(train={_fmt_int(splits.get('train'))}, "
                f"val={_fmt_int(splits.get('val'))}, "
                f"held_out={_fmt_int(splits.get('held_out'))}), "
                f"hash {_fmt_hash(summary.get('content_hash'))}; "
                f"diff v1->v2 +{_fmt_int(summary.get('diff_added'))} "
                f"-{_fmt_int(summary.get('diff_removed'))} "
                f"~{_fmt_int(summary.get('diff_changed'))}; "
                f"leakage {_fmt_int(summary.get('leakage_count'))}"
            )
            pieces.append(text)
        elif _verdict_line(dataset):
            pieces.append(_verdict_piece(dataset))
    if isinstance(golden, dict):
        summary = _dict(golden.get("summary"))
        if summary:
            gate = _dict(golden.get("gate"))
            gate_passed = _first(summary.get("gate_passed"), gate.get("passed"))
            gate_status = (
                "passed"
                if gate_passed
                else ("failed" if gate_passed is False else "unknown")
            )
            text = (
                f"golden v2 ({_md_cell(summary.get('mode'))}): "
                f"{_fmt_int(summary.get('passed'))}/{_fmt_int(summary.get('total'))} "
                f"passed ({_fmt_pct(summary.get('pass_rate'))}); "
                f"gate {gate_status} "
                f"(regressions={_fmt_int(len(_list(gate.get('regressions'))))}, "
                f"removed={_fmt_int(len(_list(gate.get('removed_cases'))))}); "
                f"prompt {_md_cell(summary.get('prompt_name'))} "
                f"v{_fmt_int(summary.get('prompt_version'))} "
                f"hash {_fmt_hash(summary.get('prompt_hash'))}"
            )
            pieces.append(text)
        elif _verdict_line(golden):
            pieces.append(_verdict_piece(golden))
    if isinstance(slices, dict):
        summary = _dict(slices.get("summary"))
        if summary:
            text = (
                f"slice gates: golden {_fmt_int(summary.get('golden_cases'))} cases "
                f"(pass {_fmt_pct(summary.get('golden_pass_rate'))}, "
                f"{_fmt_int(summary.get('golden_failed_slices'))} failed slices), "
                f"synthetic {_fmt_int(summary.get('synthetic_records'))} records "
                f"(pass {_fmt_pct(summary.get('synthetic_pass_rate'))}, "
                f"{_fmt_int(summary.get('synthetic_failed_slices'))} failed slices)"
            )
            pieces.append(text)
        elif _verdict_line(slices):
            pieces.append(_verdict_piece(slices))
    if not pieces:
        return "Golden: no data recorded."
    return "Golden: " + "; ".join(pieces) + "."


def _verdict_agents(loaded: dict[str, dict | None]) -> str:
    data = loaded.get("agent_evals")
    if not isinstance(data, dict):
        return "Agents: not run."
    summary = _dict(data.get("summary"))
    if not summary:
        verdict = _verdict_line(data)
        return f"Agents: {verdict}" if verdict else "Agents: no data recorded."
    significance = _dict(data.get("significance"))
    guarded = _dict(_dict(significance.get("guarded_vs_unguarded")).get("mcnemar"))
    retry = _dict(_dict(significance.get("retry_vs_no_retry")).get("mcnemar"))
    guarded_total = _first(guarded.get("n"), summary.get("golden_cases"))
    guarded_pass = guarded.get("a_pass")
    unguarded_pass = guarded.get("b_pass")
    if guarded_pass is None and guarded_total is not None:
        guarded_pass = _num(summary.get("guarded_pass_rate")) * _num(guarded_total)
    if unguarded_pass is None and guarded_total is not None:
        unguarded_pass = _num(summary.get("unguarded_pass_rate")) * _num(guarded_total)
    text = (
        f"coding pass@1={_fmt_num(summary.get('coding_pass_at_1'), 2)} "
        f"pass^2={_fmt_num(summary.get('coding_pass_power_2'), 2)} "
        f"(recovery={_fmt_num(summary.get('coding_recovery_rate'), 2)}); "
        f"agent retry pass@1={_fmt_num(summary.get('agent_retry_pass_at_1'), 2)} "
        f"vs no-retry {_fmt_num(summary.get('agent_no_retry_pass_at_1'), 2)} "
        f"(McNemar exact p={_fmt_num(retry.get('exact_p_value'), 4)}); "
        f"guarded {_fmt_int(guarded_pass)}/{_fmt_int(guarded_total)} vs unguarded "
        f"{_fmt_int(unguarded_pass)}/{_fmt_int(guarded_total)} "
        f"(exact p={_fmt_num(guarded.get('exact_p_value'), 4)}); "
        f"multi-agent answer correct={_fmt_bool(summary.get('multi_agent_final_answer_correct'))}"
    )
    return f"Agents: {text}."


def _verdict_flywheel(loaded: dict[str, dict | None]) -> str:
    error_analysis = loaded.get("error_analysis")
    implicit = loaded.get("implicit_signals")
    if not isinstance(error_analysis, dict) and not isinstance(implicit, dict):
        return "Flywheel: not run."
    pieces: list[str] = []
    if isinstance(error_analysis, dict):
        summary = _dict(error_analysis.get("summary"))
        if summary:
            text = (
                f"analyzed {_fmt_int(summary.get('traces'))} traces "
                f"({_fmt_int(summary.get('failure_traces'))} failures) into "
                f"{_fmt_int(summary.get('clusters'))} clusters; generated "
                f"{_fmt_int(summary.get('golden_cases'))} candidate golden cases "
                f"covering {_fmt_pct(summary.get('cluster_coverage'))} of clusters "
                f"and {_fmt_pct(summary.get('failure_coverage'))} of failures"
            )
            pieces.append(text)
        elif _verdict_line(error_analysis):
            pieces.append(_verdict_piece(error_analysis))
    if isinstance(implicit, dict):
        summary = _dict(implicit.get("summary"))
        if summary:
            text = (
                f"implicit signals: {_fmt_int(summary.get('sessions'))} sessions "
                f"({_fmt_int(summary.get('requests'))} requests): acceptance "
                f"{_fmt_pct(summary.get('acceptance_rate'))}, retry "
                f"{_fmt_pct(summary.get('retry_rate'))}, abandonment "
                f"{_fmt_pct(summary.get('abandonment_rate'))}, escalation "
                f"{_fmt_pct(summary.get('escalation_rate'))}, mean normalized edit "
                f"distance {_fmt_num(summary.get('edit_distance_mean'), 3)}, "
                f"quality proxy {_fmt_num(summary.get('overall_quality_proxy'), 3)}"
            )
            pieces.append(text)
        elif _verdict_line(implicit):
            pieces.append(_verdict_piece(implicit))
    if not pieces:
        return "Flywheel: no data recorded."
    return "Flywheel: " + "; ".join(pieces) + "."


def _verdict_online_safety(loaded: dict[str, dict | None]) -> str:
    online = loaded.get("online")
    safety = loaded.get("safety")
    if not isinstance(online, dict) and not isinstance(safety, dict):
        return "Online/safety: not run."
    pieces: list[str] = []
    if isinstance(online, dict):
        summary = _dict(online.get("summary"))
        if summary:
            real_shadow = _dict(_dict(online.get("real_model")).get("shadow"))
            real_summary = _dict(real_shadow.get("summary"))
            real_ci = _dict(real_summary.get("quality_delta_ci"))
            real_delta = _first(
                summary.get("real_model_quality_delta"),
                real_summary.get("quality_delta"),
            )
            real_low = _first(
                summary.get("real_model_quality_delta_ci_low"), real_ci.get("low")
            )
            real_high = _first(
                summary.get("real_model_quality_delta_ci_high"), real_ci.get("high")
            )
            text = (
                f"shadow quality delta "
                f"{_fmt_signed(summary.get('simulation_shadow_quality_delta'))} "
                f"(95% CI {_fmt_signed(summary.get('simulation_shadow_quality_delta_ci_low'))} "
                f"to {_fmt_signed(summary.get('simulation_shadow_quality_delta_ci_high'))}), "
                f"canary {_md_cell(summary.get('simulation_canary_status'))}, "
                f"rollback demo {_md_cell(summary.get('rollback_demo_status'))}; "
                f"real tiny-model shadow delta {_fmt_signed(real_delta)} "
                f"(95% CI {_fmt_signed(real_low)} to {_fmt_signed(real_high)}), "
                f"canary {_md_cell(summary.get('real_model_canary_status'))}"
            )
            pieces.append(text)
        elif _verdict_line(online):
            pieces.append(_verdict_piece(online))
    if isinstance(safety, dict):
        summary = _dict(safety.get("summary"))
        if summary:
            text = (
                f"safety v2: over-refusal FPR "
                f"{_fmt_pct(summary.get('over_refusal_fpr_hardened'))} (hardened) on "
                f"{_fmt_int(summary.get('benign_sensitive_count'))} benign-sensitive "
                f"prompts, harmful refusal "
                f"{_fmt_pct(summary.get('harmful_refusal_rate_hardened'))}, "
                f"ECE {_fmt_num(summary.get('calibration_ece'), 3)}, adaptive ASR "
                f"{_fmt_pct(summary.get('redteam_unguarded_asr'))} unguarded -> "
                f"{_fmt_pct(summary.get('redteam_base_guard_asr'))} base guard -> "
                f"{_fmt_pct(summary.get('redteam_hardened_guard_asr'))} hardened guard"
            )
            pieces.append(text)
        elif _verdict_line(safety):
            pieces.append(_verdict_piece(safety))
    if not pieces:
        return "Online/safety: no data recorded."
    return "Online/safety: " + "; ".join(pieces) + "."


def _verdict_evals(loaded: dict[str, dict | None]) -> str:
    sandbox = loaded.get("sandbox")
    user_sim = loaded.get("user_simulator")
    multimodal = loaded.get("multimodal")
    long_context = loaded.get("long_context")
    memory = loaded.get("memory_eval")
    present = [
        item
        for item in (sandbox, user_sim, multimodal, long_context, memory)
        if isinstance(item, dict)
    ]
    if not present:
        return "Sandbox/user/multimodal/long-context/memory: not run."
    pieces: list[str] = []
    if isinstance(sandbox, dict):
        summary = _dict(sandbox.get("summary"))
        if summary:
            docker_blocked = _first(
                summary.get("docker_blocked"),
                _dict(sandbox.get("docker")).get("blocked"),
            )
            text = (
                f"sandbox: {_md_cell(summary.get('backend_used'))} backend passed "
                f"{_fmt_int(summary.get('isolation_checks_passed'))}/"
                f"{_fmt_int(summary.get('isolation_checks_total'))} isolation checks "
                f"and {_fmt_int(summary.get('tasks_passed'))}/"
                f"{_fmt_int(summary.get('tasks_executed'))} tasks; Docker "
                f"{'blocked' if docker_blocked else 'available'}"
            )
            pieces.append(text)
        elif _verdict_line(sandbox):
            pieces.append(_verdict_piece(sandbox))
    if isinstance(user_sim, dict):
        summary = _dict(user_sim.get("summary"))
        if summary:
            text = (
                f"user simulator: {_fmt_int(summary.get('policies_succeeded'))}/"
                f"{_fmt_int(summary.get('policies_evaluated'))} policies succeeded; "
                f"{_fmt_int(summary.get('total_constraint_violations'))} constraint "
                f"violations across {_fmt_int(summary.get('total_turns'))} turns"
            )
            pieces.append(text)
        elif _verdict_line(user_sim):
            pieces.append(_verdict_piece(user_sim))
    if isinstance(multimodal, dict):
        summary = _dict(multimodal.get("summary"))
        if summary:
            text = (
                f"multimodal: OCR MLP "
                f"{_fmt_pct(summary.get('ocr_mlp_clean_accuracy'))} clean / "
                f"{_fmt_pct(summary.get('ocr_mlp_noisy_accuracy'))} noisy; UI grounding "
                f"{_fmt_pct(summary.get('ui_iou_hit_rate'))} IoU hit; audio "
                f"{_md_cell(summary.get('audio_status'))}: ASR mean "
                f"{_fmt_num(summary.get('asr_mean_latency_s'), 2)}s "
                f"(RTF {_fmt_num(summary.get('asr_mean_rtf'), 2)}), WER "
                f"{_fmt_num(summary.get('audio_mean_wer'), 2)}"
            )
            pieces.append(text)
        elif _verdict_line(multimodal):
            pieces.append(_verdict_piece(multimodal))
    if isinstance(long_context, dict):
        summary = _dict(long_context.get("summary"))
        if summary:
            text = (
                f"long-context: model 2-hop "
                f"{_fmt_num(summary.get('model_2hop_mean_accuracy'), 3)} / 3-hop "
                f"{_fmt_num(summary.get('model_3hop_mean_accuracy'), 3)} vs pattern "
                f"{_fmt_num(summary.get('pattern_2hop_mean_accuracy'), 3)}/"
                f"{_fmt_num(summary.get('pattern_3hop_mean_accuracy'), 3)}; "
                f"context-rot {_fmt_int(summary.get('context_rot_first_length'))}->"
                f"{_fmt_int(summary.get('context_rot_last_length'))} "
                f"{_fmt_num(summary.get('context_rot_first_accuracy'), 3)}->"
                f"{_fmt_num(summary.get('context_rot_last_accuracy'), 3)} "
                f"(drop {_fmt_signed(summary.get('context_rot_drop'), 3)}); "
                f"LITM middle-minus-edges "
                f"{_fmt_signed(summary.get('lost_in_middle_128_middle_minus_edges'), 3)}/"
                f"{_fmt_signed(summary.get('lost_in_middle_256_middle_minus_edges'), 3)}/"
                f"{_fmt_signed(summary.get('lost_in_middle_512_middle_minus_edges'), 3)}"
            )
            pieces.append(text)
        elif _verdict_line(long_context):
            pieces.append(_verdict_piece(long_context))
    if isinstance(memory, dict):
        summary = _dict(memory.get("summary"))
        if summary:
            forgetting = _dict(memory.get("forgetting_curve"))
            delays = _list(forgetting.get("delays"))
            sessions = max(delays) if delays else None
            text = (
                f"memory: cross-session recall@3 keyword "
                f"{_fmt_num(summary.get('keyword_recall_at_k'), 2)} / semantic "
                f"{_fmt_num(summary.get('semantic_recall_at_k'), 2)} / hybrid "
                f"{_fmt_num(summary.get('hybrid_recall_at_k'), 2)}; MRR semantic "
                f"{_fmt_num(summary.get('semantic_mrr'), 2)}; forgetting curve "
                f"(decay {_fmt_num(summary.get('forgetting_headline_decay_rate'), 2)}) "
                f"recall {_fmt_num(summary.get('forgetting_initial_recall'), 2)}->"
                f"{_fmt_num(summary.get('forgetting_final_recall'), 2)}"
            )
            if sessions is not None:
                text += f" over {_fmt_int(sessions)} sessions"
            pieces.append(text)
        elif _verdict_line(memory):
            pieces.append(_verdict_piece(memory))
    if not pieces:
        return "Sandbox/user/multimodal/long-context/memory: no data recorded."
    return "Sandbox/user/multimodal/long-context/memory: " + "; ".join(pieces) + "."


def _verdict_harness(loaded: dict[str, dict | None]) -> str:
    data = loaded.get("harness")
    if not isinstance(data, dict):
        return "Harness: not run."
    summary = _dict(data.get("summary"))
    if not summary:
        verdict = _verdict_line(data)
        return f"Harness: {verdict}" if verdict else "Harness: no data recorded."
    text = (
        f"eval harness ({_md_cell(summary.get('tier'))} tier): "
        f"{_fmt_int(summary.get('suites_ok'))}/"
        f"{_fmt_int(len(_list(summary.get('suites_requested'))))} suites ok; "
        f"parallel judge {_fmt_ratio(summary.get('parallel_speedup'))}; "
        f"cache {_fmt_ratio(summary.get('cache_speedup'))}; "
        f"fast {_fmt_int(summary.get('fast_tier_items'))} items/"
        f"{_fmt_num(summary.get('fast_tier_latency_ms'), 1)}ms vs full "
        f"{_fmt_int(summary.get('full_tier_items'))} items/"
        f"{_fmt_num(summary.get('full_tier_latency_ms'), 1)}ms; "
        f"golden {_fmt_int(summary.get('golden_passed'))}/"
        f"{_fmt_int(summary.get('golden_total'))}; "
        f"judge mean {_fmt_num(summary.get('judge_mean_score'), 2)}"
    )
    return f"Harness: {text}."


def _verdict(loaded: dict[str, dict | None]) -> str:
    pieces = [
        _verdict_judge(loaded),
        _verdict_golden(loaded),
        _verdict_agents(loaded),
        _verdict_flywheel(loaded),
        _verdict_online_safety(loaded),
        _verdict_evals(loaded),
        _verdict_harness(loaded),
    ]
    return "**Verdict:** " + " ".join(pieces)


# ---------------------------------------------------------------------------
# Section blocks
# ---------------------------------------------------------------------------


def _judge_v2_block(data: dict | None) -> str:
    lines = ["### Judge v2 (binary + CoT)"]
    if not isinstance(data, dict):
        lines.append(_missing_note(RESULTS_FILES["judge"], "judge_v2", "Judge v2"))
        return "\n\n".join(lines)
    verdict = _verdict_line(data)
    if verdict:
        lines.append(f"**Verdict:** {verdict}")
    summary = _dict(data.get("summary"))
    calibration = _dict(data.get("calibration"))
    bias = _dict(data.get("bias_tests"))
    if summary:
        rows = [
            ("Judge backend", _md_cell(summary.get("judge_backend"))),
            ("Model", _md_cell(summary.get("model_id"))),
            ("Generations", _fmt_int(summary.get("n_generations"))),
            ("Judge errors", _fmt_int(summary.get("judge_errors"))),
            ("Mean score (1–5)", _fmt_num(summary.get("local_mean_score"), 2)),
            ("Pass rate", _fmt_pct(summary.get("local_pass_rate"))),
            ("Binary rubric pass rate", _fmt_pct(summary.get("binary_rubric_pass_rate"))),
            ("Phase-8 rubric mean", _fmt_num(summary.get("phase8_rubric_mean"), 2)),
            (
                "Binary kappa vs binary rubric",
                _fmt_num(summary.get("binary_kappa_vs_binary_rubric"), 3),
            ),
            (
                "Binary precision vs binary rubric",
                _fmt_num(summary.get("binary_precision_vs_binary_rubric"), 3),
            ),
            (
                "Binary recall vs binary rubric",
                _fmt_num(summary.get("binary_recall_vs_binary_rubric"), 3),
            ),
            (
                "Binary F1 vs binary rubric",
                _fmt_num(summary.get("binary_f1_vs_binary_rubric"), 3),
            ),
            (
                "Quadratic-weighted kappa vs binary rubric",
                _fmt_num(summary.get("quadratic_weighted_kappa_vs_binary_rubric"), 3),
            ),
            (
                "Binary kappa vs phase-8 rubric",
                _fmt_num(summary.get("binary_kappa_vs_phase8_rubric"), 3),
            ),
            (
                "Quadratic-weighted kappa vs phase-8 rubric",
                _fmt_num(summary.get("quadratic_weighted_kappa_vs_phase8_rubric"), 3),
            ),
            (
                "Pearson r vs phase-8 rubric",
                _fmt_num(summary.get("pearson_r_vs_phase8_rubric"), 3),
            ),
            (
                "Spearman rho vs phase-8 rubric",
                _fmt_num(summary.get("spearman_rho_vs_phase8_rubric"), 3),
            ),
            (
                "Mean abs diff vs phase-8 rubric",
                _fmt_num(summary.get("mean_abs_diff_vs_phase8_rubric"), 3),
            ),
            (
                "Within-one rate vs phase-8 rubric",
                _fmt_pct(summary.get("within_one_rate_vs_phase8_rubric")),
            ),
            (
                "Position-swap consistency",
                _fmt_pct(summary.get("position_swap_consistency")),
            ),
            ("Verbosity bias rate", _fmt_pct(summary.get("verbosity_bias_rate"))),
            ("Self-preference rate", _fmt_pct(summary.get("self_preference_rate"))),
            (
                "Human labels",
                f"{_md_cell(summary.get('human_labels_status'))} "
                f"({_fmt_int(summary.get('human_labels_labeled'))} labeled)",
            ),
            (
                "Blocked",
                _fmt_bool(_first(summary.get("blocked"), data.get("blocked"))),
            ),
        ]
        lines.append(_metric_table(rows))
    else:
        lines.append("_Summary metrics not recorded._")

    if calibration:
        lines.append("#### Calibration")
        cal_rows = []
        for label, key in (
            ("vs binary rubric", "vs_binary_rubric"),
            ("vs phase-8 rubric", "vs_phase8_rubric"),
        ):
            row = _dict(calibration.get(key))
            binary = _dict(row.get("binary"))
            likert = _dict(row.get("likert"))
            cal_rows.append(
                [
                    label,
                    _fmt_int(row.get("n")),
                    _fmt_num(binary.get("precision"), 3),
                    _fmt_num(binary.get("recall"), 3),
                    _fmt_num(binary.get("f1"), 3),
                    _fmt_num(binary.get("kappa"), 3),
                    _fmt_num(row.get("quadratic_weighted_kappa"), 3),
                    _fmt_num(likert.get("pearson_r"), 3),
                    _fmt_num(likert.get("spearman_rho"), 3),
                    _fmt_num(likert.get("mean_abs_diff"), 3),
                    _fmt_pct(likert.get("within_one_rate")),
                ]
            )
        lines.append(
            _md_table(
                [
                    "Comparison",
                    "n",
                    "Binary precision",
                    "Binary recall",
                    "Binary F1",
                    "Binary kappa",
                    "QWK",
                    "Likert Pearson",
                    "Likert Spearman",
                    "Mean abs diff",
                    "Within-one",
                ],
                cal_rows,
                right={1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
            )
        )
        human = _dict(calibration.get("human_labels"))
        if human:
            lines.append("#### Human labels")
            lines.append(
                _metric_table(
                    [
                        ("Path", _md_cell(human.get("path"))),
                        ("Rows", _fmt_int(human.get("rows"))),
                        ("Labeled rows", _fmt_int(human.get("labeled_rows"))),
                        ("Status", _md_cell(human.get("status"))),
                        ("Binary agreement", _md_cell(human.get("binary"))),
                        (
                            "Quadratic-weighted kappa",
                            _fmt_num(human.get("quadratic_weighted_kappa"), 3),
                        ),
                        ("Likert agreement", _md_cell(human.get("likert"))),
                    ]
                )
            )
            if human.get("note"):
                lines.append(f"_{_md_cell(human.get('note'))}_")

    if bias:
        lines.append("#### Bias tests")
        pos = _dict(bias.get("position_swap"))
        verb = _dict(bias.get("verbosity"))
        selfp = _dict(bias.get("self_preference"))
        verb_cons, verb_cons_rate = _consistency_pair(
            verb.get("n_pairs"), verb.get("inconsistent")
        )
        self_cons, self_cons_rate = _consistency_pair(
            selfp.get("n_pairs"), selfp.get("inconsistent")
        )
        bias_rows = [
            [
                "Position swap",
                _fmt_int(pos.get("n")),
                _fmt_int(pos.get("consistent")),
                _fmt_int(pos.get("inconsistent")),
                _fmt_pct(pos.get("consistency_rate")),
                _fmt_pct(pos.get("tie_rate")),
                "—",
                f"parse errors: {_fmt_int(pos.get('parse_errors'))}",
            ],
            [
                "Verbosity",
                _fmt_int(verb.get("n_pairs")),
                verb_cons,
                _fmt_int(verb.get("inconsistent")),
                verb_cons_rate,
                _fmt_pct(verb.get("tie_rate")),
                _fmt_pct(verb.get("bias_rate")),
                f"verbose wins: {_fmt_int(verb.get('verbose_wins'))}, "
                f"concise wins: {_fmt_int(verb.get('concise_wins'))}",
            ],
            [
                "Self-preference",
                _fmt_int(selfp.get("n_pairs")),
                self_cons,
                _fmt_int(selfp.get("inconsistent")),
                self_cons_rate,
                _fmt_pct(selfp.get("tie_rate")),
                _fmt_pct(selfp.get("self_preference_rate")),
                f"own wins: {_fmt_int(selfp.get('own_wins'))}, "
                f"tiny wins: {_fmt_int(selfp.get('tiny_wins'))}",
            ],
        ]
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
                bias_rows,
                right={1, 2, 3, 4, 5, 6},
            )
        )
        likert_rows = []
        verb_likert = _dict(verb.get("likert"))
        if verb_likert:
            likert_rows.append(
                [
                    "Verbosity",
                    _fmt_int(verb_likert.get("n_pairs")),
                    _fmt_num(verb_likert.get("concise_mean"), 3),
                    _fmt_num(verb_likert.get("verbose_mean"), 3),
                    _fmt_signed(verb_likert.get("mean_score_delta"), 3),
                    _fmt_pct(verb_likert.get("verbose_score_win_rate")),
                ]
            )
        self_likert = _dict(selfp.get("likert"))
        if self_likert:
            likert_rows.append(
                [
                    "Self-preference",
                    _fmt_int(self_likert.get("n_pairs")),
                    _fmt_num(self_likert.get("own_mean"), 3),
                    _fmt_num(self_likert.get("tiny_mean"), 3),
                    _fmt_signed(self_likert.get("mean_score_delta"), 3),
                    _fmt_pct(self_likert.get("own_score_win_rate")),
                ]
            )
        if likert_rows:
            lines.append("#### Bias-test Likert scores")
            lines.append(
                _md_table(
                    [
                        "Test",
                        "n pairs",
                        "Baseline mean",
                        "Comparison mean",
                        "Delta",
                        "Comparison win rate",
                    ],
                    likert_rows,
                    right={1, 2, 3, 4, 5},
                )
            )
    if _first(summary.get("blocked"), data.get("blocked")):
        blocker = _first(data.get("blocker"), summary.get("blocker"))
        note = "**Blocked:** judge v2 reported blocked=true"
        if blocker:
            note += f" — {_md_cell(blocker)}"
        lines.append(note + ".")
    return "\n\n".join(lines)


def _pairwise_block(data: dict | None) -> str:
    lines = ["### Pairwise, Bradley-Terry, and Elo"]
    if not isinstance(data, dict):
        lines.append(
            _missing_note(RESULTS_FILES["pairwise"], "pairwise", "Pairwise")
        )
        return "\n\n".join(lines)
    verdict = _verdict_line(data)
    if verdict:
        lines.append(f"**Verdict:** {verdict}")
    summary = _dict(data.get("summary"))
    if summary:
        lines.append(
            _metric_table(
                [
                    ("Systems", _fmt_int(summary.get("n_systems"))),
                    ("Prompts", _fmt_int(summary.get("n_prompts"))),
                    ("Pairings", _fmt_int(summary.get("n_pairings"))),
                    ("Judge calls", _fmt_int(summary.get("n_judge_calls"))),
                    (
                        "Position-swap consistency",
                        _fmt_pct(summary.get("position_swap_consistency")),
                    ),
                    ("Parse errors", _fmt_int(summary.get("parse_errors"))),
                    ("BT top system", _md_cell(summary.get("bt_top_system"))),
                    ("Elo top system", _md_cell(summary.get("elo_top_system"))),
                    ("Rubric top system", _md_cell(summary.get("rubric_top_system"))),
                    (
                        "Local pointwise top system",
                        _md_cell(summary.get("local_pointwise_top_system")),
                    ),
                    (
                        "Blocked",
                        _fmt_bool(_first(summary.get("blocked"), data.get("blocked"))),
                    ),
                ]
            )
        )
    systems = _pairwise_systems(data)
    if systems and summary:
        bt = _dict(summary.get("bt_ratings"))
        bt_elo = _dict(summary.get("bt_elo"))
        elo = _dict(summary.get("elo_ratings"))
        rubric = _dict(summary.get("rubric_bt_ratings"))
        pointwise = _dict(summary.get("local_pointwise_means"))
        rows = []
        for system in systems:
            rows.append(
                [
                    system,
                    _fmt_num(bt.get(system), 3),
                    _fmt_num(bt_elo.get(system), 1),
                    _fmt_num(elo.get(system), 1),
                    _fmt_num(rubric.get(system), 3),
                    _fmt_num(pointwise.get(system), 3),
                ]
            )
        lines.append("#### System ratings")
        lines.append(
            _md_table(
                [
                    "System",
                    "BT rating",
                    "BT Elo",
                    "Elo rating",
                    "Rubric BT",
                    "Local pointwise mean",
                ],
                rows,
                right={1, 2, 3, 4, 5},
            )
        )

    bt_fit = _dict(data.get("bradley_terry"))
    elo_fit = _dict(data.get("elo"))
    if bt_fit or elo_fit:
        lines.append("#### Bradley-Terry and Elo fits")
        fit_rows = []
        if bt_fit:
            fit_rows.append(
                [
                    "Bradley-Terry",
                    _fmt_int(bt_fit.get("n_games")),
                    _fmt_int(bt_fit.get("n_ties")),
                    _fmt_int(bt_fit.get("iterations")),
                    _fmt_bool(bt_fit.get("converged")),
                    _fmt_num(bt_fit.get("log_likelihood"), 3),
                    _md_cell(bt_fit.get("tie_policy")),
                    _fmt_num(bt_fit.get("l2"), 3),
                ]
            )
        if elo_fit:
            fit_rows.append(
                [
                    "Elo",
                    _fmt_int(elo_fit.get("n_games")),
                    "—",
                    "—",
                    "—",
                    "—",
                    _fmt_num(elo_fit.get("tie_score"), 2),
                    _fmt_num(elo_fit.get("k"), 1),
                ]
            )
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
                    "L2 / K",
                ],
                fit_rows,
                right={1, 2, 3, 5, 7},
            )
        )
        if bt_fit:
            bootstrap = _dict(bt_fit.get("bootstrap"))
            if bootstrap:
                lines.append("#### Bootstrap confidence intervals")
                boot_rows = []
                bt_est = _dict(bootstrap.get("estimate"))
                bt_low = _dict(bootstrap.get("ci_low"))
                bt_high = _dict(bootstrap.get("ci_high"))
                elo_est = _dict(bootstrap.get("elo_estimate"))
                elo_low = _dict(bootstrap.get("elo_ci_low"))
                elo_high = _dict(bootstrap.get("elo_ci_high"))
                elo_boot = _dict(elo_fit.get("bootstrap"))
                elo_rating = _dict(elo_fit.get("ratings"))
                elo_ci_low = _dict(elo_boot.get("ci_low"))
                elo_ci_high = _dict(elo_boot.get("ci_high"))
                for system in systems:
                    boot_rows.append(
                        [
                            system,
                            _fmt_num(bt_est.get(system), 3),
                            _fmt_ci(bt_low.get(system), bt_high.get(system), 3),
                            _fmt_num(elo_est.get(system), 1),
                            _fmt_ci(elo_low.get(system), elo_high.get(system), 1),
                            _fmt_num(elo_rating.get(system), 1),
                            _fmt_ci(
                                elo_ci_low.get(system), elo_ci_high.get(system), 1
                            ),
                        ]
                    )
                lines.append(
                    _md_table(
                        [
                            "System",
                            "BT rating",
                            "BT 95% CI",
                            "BT Elo",
                            "BT Elo 95% CI",
                            "Elo rating",
                            "Elo 95% CI",
                        ],
                        boot_rows,
                        right={1, 2, 3, 4, 5, 6},
                    )
                )

    position_swap = _dict(data.get("position_swap"))
    if position_swap:
        lines.append("#### Position swap")
        lines.append(
            _metric_table(
                [
                    ("Pairs", _fmt_int(position_swap.get("n"))),
                    ("Consistent", _fmt_int(position_swap.get("consistent"))),
                    ("Inconsistent", _fmt_int(position_swap.get("inconsistent"))),
                    (
                        "Consistency rate",
                        _fmt_pct(position_swap.get("consistency_rate")),
                    ),
                    ("Tie rate", _fmt_pct(position_swap.get("tie_rate"))),
                    ("Parse errors", _fmt_int(position_swap.get("parse_errors"))),
                ]
            )
        )

    rubric_baseline = _dict(data.get("rubric_baseline"))
    if rubric_baseline:
        lines.append("#### Rubric pairwise baseline")
        rubric_bt = _dict(rubric_baseline.get("bradley_terry"))
        rubric_elo = _dict(rubric_baseline.get("elo"))
        rubric_bt_ratings = _dict(rubric_bt.get("ratings"))
        rubric_bt_elo = _dict(rubric_bt.get("elo"))
        rubric_elo_ratings = _dict(rubric_elo.get("ratings"))
        rows = []
        for system in systems:
            rows.append(
                [
                    system,
                    _fmt_num(rubric_bt_ratings.get(system), 3),
                    _fmt_num(rubric_bt_elo.get(system), 1),
                    _fmt_num(rubric_elo_ratings.get(system), 1),
                ]
            )
        lines.append(
            _md_table(
                ["System", "Rubric BT", "Rubric BT Elo", "Rubric Elo"],
                rows,
                right={1, 2, 3},
            )
        )

    local_pointwise = _dict(data.get("local_pointwise"))
    if local_pointwise:
        lines.append("#### Local pointwise Likert")
        scores = _dict(local_pointwise.get("scores"))
        rows = []
        for system in systems:
            row = _dict(scores.get(system))
            rows.append(
                [
                    system,
                    _fmt_num(row.get("mean"), 3),
                    _fmt_ci(row.get("ci_low"), row.get("ci_high"), 3),
                    _fmt_int(row.get("n")),
                ]
            )
        lines.append(
            _md_table(
                ["System", "Mean", "95% CI", "n"],
                rows,
                right={1, 2, 3},
            )
        )
    if _first(summary.get("blocked"), data.get("blocked")):
        blocker = _first(data.get("blocker"), summary.get("blocker"))
        note = "**Blocked:** pairwise run reported blocked=true"
        if blocker:
            note += f" — {_md_cell(blocker)}"
        lines.append(note + ".")
    return "\n\n".join(lines)


def _golden_v2_block(data: dict | None) -> str:
    lines = ["### Golden set v2"]
    if not isinstance(data, dict):
        lines.append(
            _missing_note(RESULTS_FILES["golden"], "golden_v2", "Golden set v2")
        )
        return "\n\n".join(lines)
    verdict = _verdict_line(data)
    if verdict:
        lines.append(f"**Verdict:** {verdict}")
    summary = _dict(data.get("summary"))
    gate = _dict(data.get("gate"))
    if summary:
        lines.append(
            _metric_table(
                [
                    ("Mode", _md_cell(summary.get("mode"))),
                    ("Total cases", _fmt_int(summary.get("total"))),
                    ("Passed", _fmt_int(summary.get("passed"))),
                    ("Failed", _fmt_int(summary.get("failed"))),
                    ("Pass rate", _fmt_pct(summary.get("pass_rate"))),
                    (
                        "Gate passed",
                        _fmt_bool(
                            _first(summary.get("gate_passed"), gate.get("passed"))
                        ),
                    ),
                    (
                        "Regressions",
                        _fmt_int(len(_list(gate.get("regressions")))),
                    ),
                    (
                        "Removed cases",
                        _fmt_int(len(_list(gate.get("removed_cases")))),
                    ),
                    ("Added cases", _fmt_int(len(_list(gate.get("added_cases"))))),
                    ("New passes", _fmt_int(len(_list(gate.get("new_passes"))))),
                    (
                        "Pass rate dropped",
                        _fmt_bool(
                            _first(
                                summary.get("pass_rate_dropped"),
                                gate.get("pass_rate_dropped"),
                            )
                        ),
                    ),
                    (
                        "Baseline pass rate",
                        _fmt_pct(summary.get("baseline_pass_rate")),
                    ),
                    ("Baseline total", _fmt_int(summary.get("baseline_total"))),
                    ("Prompt name", _md_cell(summary.get("prompt_name"))),
                    ("Prompt version", _fmt_int(summary.get("prompt_version"))),
                    ("Prompt hash", _fmt_hash(summary.get("prompt_hash"))),
                    (
                        "Rendered prompt cases",
                        _fmt_int(summary.get("rendered_prompt_cases")),
                    ),
                    (
                        "Unique rendered prompts",
                        _fmt_int(summary.get("unique_rendered_prompts")),
                    ),
                    ("Dataset version", _fmt_int(summary.get("dataset_version"))),
                    ("Dataset hash", _fmt_hash(summary.get("dataset_hash"))),
                    (
                        "Dataset records",
                        _fmt_int(summary.get("dataset_num_records")),
                    ),
                    ("Leakage count", _fmt_int(summary.get("leakage_count"))),
                ]
            )
        )
    by_category = _dict(summary.get("by_category"))
    if not by_category:
        by_category = _dict(_dict(summary.get("by_slice")).get("category"))
    if by_category:
        lines.append("#### Pass rate by category")
        rows = []
        for name, row in by_category.items():
            row = _dict(row)
            rows.append(
                [
                    name,
                    _fmt_int(row.get("total")),
                    _fmt_int(row.get("passed")),
                    _fmt_int(row.get("failed")),
                    _fmt_pct(row.get("pass_rate")),
                ]
            )
        lines.append(
            _md_table(
                ["Category", "Total", "Passed", "Failed", "Pass rate"],
                rows,
                right={1, 2, 3, 4},
            )
        )
    by_slice = _dict(summary.get("by_slice"))
    for label, key in (("split", "Split"), ("source", "Source")):
        mapping = _dict(by_slice.get(label))
        if not mapping:
            continue
        lines.append(f"#### Pass rate by {label}")
        rows = []
        for name, row in mapping.items():
            row = _dict(row)
            rows.append(
                [
                    name,
                    _fmt_int(row.get("total")),
                    _fmt_int(row.get("passed")),
                    _fmt_int(row.get("failed")),
                    _fmt_pct(row.get("pass_rate")),
                ]
            )
        lines.append(
            _md_table(
                [key, "Total", "Passed", "Failed", "Pass rate"],
                rows,
                right={1, 2, 3, 4},
            )
        )
    if gate:
        lines.append("#### CI gate")
        reasons = _list(gate.get("reasons"))
        lines.append(
            _metric_table(
                [
                    ("Passed", _fmt_bool(gate.get("passed"))),
                    ("Regressions", _fmt_int(len(_list(gate.get("regressions"))))),
                    (
                        "Removed cases",
                        _fmt_int(len(_list(gate.get("removed_cases")))),
                    ),
                    ("Added cases", _fmt_int(len(_list(gate.get("added_cases"))))),
                    (
                        "Pass rate dropped",
                        _fmt_bool(gate.get("pass_rate_dropped")),
                    ),
                    ("Reasons", _fmt_list(reasons) if reasons else "none"),
                ]
            )
        )

    prompt_registry = _dict(data.get("prompt_registry"))
    prompt = _dict(data.get("prompt"))
    if prompt_registry or prompt:
        lines.append("#### Prompt registry integration")
        if prompt_registry:
            lines.append(
                _metric_table(
                    [
                        ("Prompts", _fmt_int(prompt_registry.get("num_prompts"))),
                        (
                            "Total versions",
                            _fmt_int(prompt_registry.get("total_versions")),
                        ),
                        (
                            "History entries",
                            _fmt_int(prompt_registry.get("history_entries")),
                        ),
                    ]
                )
            )
            prompts = _dict(prompt_registry.get("prompts"))
            if prompts:
                rows = []
                for name, entry in prompts.items():
                    entry = _dict(entry)
                    active = entry.get("active")
                    versions = [_dict(item) for item in _list(entry.get("versions"))]
                    active_version = {}
                    for version in versions:
                        if version.get("version") == active:
                            active_version = version
                            break
                    rows.append(
                        [
                            name,
                            _fmt_int(active),
                            _fmt_int(len(versions)),
                            _fmt_hash(active_version.get("hash")),
                            _md_cell(active_version.get("description")),
                            _fmt_list(active_version.get("placeholders")),
                        ]
                    )
                lines.append(
                    _md_table(
                        [
                            "Prompt",
                            "Active version",
                            "Versions",
                            "Active hash",
                            "Description",
                            "Placeholders",
                        ],
                        rows,
                        right={1, 2},
                    )
                )
        if prompt:
            lines.append(
                _metric_table(
                    [
                        ("Active prompt", _md_cell(prompt.get("name"))),
                        ("Version", _fmt_int(prompt.get("version"))),
                        ("Hash", _fmt_hash(prompt.get("hash"))),
                        ("Description", _md_cell(prompt.get("description"))),
                        ("Placeholders", _fmt_list(prompt.get("placeholders"))),
                    ]
                )
            )
            preview = prompt.get("template_preview")
            if preview:
                lines.append("```text\n" + str(preview) + "\n```")
    return "\n\n".join(lines)


def _dataset_block(data: dict | None) -> str:
    lines = ["### Dataset versioning"]
    if not isinstance(data, dict):
        lines.append(
            _missing_note(
                RESULTS_FILES["dataset"], "dataset_versioning", "Dataset versioning"
            )
        )
        return "\n\n".join(lines)
    verdict = _verdict_line(data)
    if verdict:
        lines.append(f"**Verdict:** {verdict}")
    summary = _dict(data.get("summary"))
    if summary:
        splits = _dict(summary.get("splits"))
        lines.append(
            _metric_table(
                [
                    ("Dataset", _md_cell(summary.get("dataset_name"))),
                    ("Version", _fmt_int(summary.get("version"))),
                    ("Content hash", _fmt_hash(summary.get("content_hash"), 16)),
                    ("Records", _fmt_int(summary.get("num_records"))),
                    ("Train", _fmt_int(splits.get("train"))),
                    ("Val", _fmt_int(splits.get("val"))),
                    ("Held-out", _fmt_int(splits.get("held_out"))),
                    ("Leakage count", _fmt_int(summary.get("leakage_count"))),
                    ("Leakage exact", _fmt_int(summary.get("leakage_exact"))),
                    ("Leakage near", _fmt_int(summary.get("leakage_near"))),
                    (
                        "Near-dup threshold",
                        _fmt_num(summary.get("near_dup_threshold"), 2),
                    ),
                    ("Has leakage", _fmt_bool(summary.get("has_leakage"))),
                    ("Diff added", _fmt_int(summary.get("diff_added"))),
                    ("Diff removed", _fmt_int(summary.get("diff_removed"))),
                    ("Diff changed", _fmt_int(summary.get("diff_changed"))),
                    ("Diff unchanged", _fmt_int(summary.get("diff_unchanged"))),
                    ("v1 version", _fmt_int(summary.get("v1_version"))),
                    ("v1 records", _fmt_int(summary.get("v1_num_records"))),
                    ("v1 hash", _fmt_hash(summary.get("v1_hash"))),
                    (
                        "Registry versions",
                        _fmt_int(summary.get("registry_versions")),
                    ),
                    ("Manifest hash", _fmt_hash(summary.get("manifest_hash"))),
                ]
            )
        )
    versions = _dict(data.get("versions"))
    if not versions:
        registry = _dict(data.get("registry"))
        datasets = _dict(registry.get("datasets"))
        golden = _dict(datasets.get("golden"))
        version_list = _list(golden.get("versions"))
        versions = {f"v{_dict(item).get('version')}": item for item in version_list}
    if versions:
        lines.append("#### Versions")
        rows = []
        for key, entry in versions.items():
            entry = _dict(entry)
            splits = _dict(entry.get("splits"))
            rows.append(
                [
                    f"v{_fmt_int(entry.get('version'))}",
                    _fmt_int(entry.get("num_records")),
                    _fmt_int(splits.get("train")),
                    _fmt_int(splits.get("val")),
                    _fmt_int(splits.get("held_out")),
                    _fmt_hash(entry.get("content_hash")),
                    _md_cell(entry.get("description")),
                ]
            )
        lines.append(
            _md_table(
                [
                    "Version",
                    "Records",
                    "Train",
                    "Val",
                    "Held-out",
                    "Content hash",
                    "Description",
                ],
                rows,
                right={1, 2, 3, 4},
            )
        )
    diff = _dict(data.get("diff"))
    if diff:
        diff_summary = _dict(diff.get("summary"))
        lines.append("#### Diff v1 -> v2")
        lines.append(
            _metric_table(
                [
                    (
                        "Added",
                        _fmt_int(
                            _first(
                                diff_summary.get("added"),
                                len(_list(diff.get("added"))),
                            )
                        ),
                    ),
                    (
                        "Removed",
                        _fmt_int(
                            _first(
                                diff_summary.get("removed"),
                                len(_list(diff.get("removed"))),
                            )
                        ),
                    ),
                    (
                        "Changed",
                        _fmt_int(
                            _first(
                                diff_summary.get("changed"),
                                len(_list(diff.get("changed"))),
                            )
                        ),
                    ),
                    (
                        "Unchanged",
                        _fmt_int(
                            _first(
                                diff_summary.get("unchanged"),
                                diff.get("unchanged"),
                            )
                        ),
                    ),
                    (
                        "Order changed",
                        _fmt_bool(
                            _first(
                                diff_summary.get("order_changed"),
                                diff.get("order_changed"),
                            )
                        ),
                    ),
                    ("Total old", _fmt_int(diff_summary.get("total_old"))),
                    ("Total new", _fmt_int(diff_summary.get("total_new"))),
                ]
            )
        )
    leakage = _dict(data.get("leakage"))
    if leakage:
        checked = _dict(leakage.get("checked"))
        lines.append("#### Leakage check")
        lines.append(
            _metric_table(
                [
                    ("Train split", _md_cell(leakage.get("train_split"))),
                    ("Eval splits", _fmt_list(leakage.get("eval_splits"))),
                    (
                        "Near-dup threshold",
                        _fmt_num(leakage.get("near_dup_threshold"), 2),
                    ),
                    ("Checked train", _fmt_int(checked.get("train"))),
                    ("Checked eval", _fmt_int(checked.get("eval"))),
                    ("Checked unassigned", _fmt_int(checked.get("unassigned"))),
                    (
                        "Exact duplicates",
                        _fmt_int(len(_list(leakage.get("exact_duplicates")))),
                    ),
                    (
                        "Near duplicates",
                        _fmt_int(len(_list(leakage.get("near_duplicates")))),
                    ),
                    ("Leakage count", _fmt_int(leakage.get("leakage_count"))),
                    ("Has leakage", _fmt_bool(leakage.get("has_leakage"))),
                ]
            )
        )
    categories = _dict(summary.get("categories"))
    if categories:
        lines.append("#### Category distribution")
        lines.append(
            _md_table(
                ["Category", "Records"],
                [[name, _fmt_int(count)] for name, count in categories.items()],
                right={1},
            )
        )
    sources = _dict(summary.get("sources"))
    if sources:
        lines.append("#### Source distribution")
        lines.append(
            _md_table(
                ["Source", "Records"],
                [[name, _fmt_int(count)] for name, count in sources.items()],
                right={1},
            )
        )
    manifest = _dict(data.get("manifest"))
    if manifest:
        lines.append("#### Manifest")
        lines.append(
            _metric_table(
                [
                    ("Schema version", _fmt_int(manifest.get("schema_version"))),
                    ("Name", _md_cell(manifest.get("name"))),
                    ("Version", _fmt_int(manifest.get("version"))),
                    ("Content hash", _fmt_hash(manifest.get("content_hash"), 16)),
                    ("Records", _fmt_int(manifest.get("num_records"))),
                    ("Fields", _fmt_list(manifest.get("fields"))),
                    ("Description", _md_cell(manifest.get("description"))),
                    ("Created at", _md_cell(manifest.get("created_at"))),
                    ("JSONL file", _md_cell(manifest.get("jsonl_file"))),
                ]
            )
        )
    return "\n\n".join(lines)


def _agent_evals_block(data: dict | None) -> str:
    lines = ["### Agent metrics"]
    if not isinstance(data, dict):
        lines.append(
            _missing_note(RESULTS_FILES["agent_evals"], "agent_evals", "Agent evals")
        )
        return "\n\n".join(lines)
    verdict = _verdict_line(data)
    if verdict:
        lines.append(f"**Verdict:** {verdict}")
    summary = _dict(data.get("summary"))
    if summary:
        lines.append(
            _metric_table(
                [
                    ("Coding trials", _fmt_int(summary.get("coding_trials"))),
                    (
                        "Coding pass@1",
                        _fmt_num(summary.get("coding_pass_at_1"), 3),
                    ),
                    (
                        "Coding pass@2",
                        _fmt_num(summary.get("coding_pass_at_2"), 3),
                    ),
                    (
                        "Coding pass^2",
                        _fmt_num(summary.get("coding_pass_power_2"), 3),
                    ),
                    (
                        "Coding mean step efficiency",
                        _fmt_num(summary.get("coding_mean_step_efficiency"), 3),
                    ),
                    (
                        "Coding argument accuracy",
                        _fmt_num(summary.get("coding_argument_accuracy"), 3),
                    ),
                    (
                        "Coding tool call success rate",
                        _fmt_num(summary.get("coding_tool_call_success_rate"), 3),
                    ),
                    (
                        "Coding recovery rate",
                        _fmt_num(summary.get("coding_recovery_rate"), 3),
                    ),
                    (
                        "Coding final answer accuracy",
                        _fmt_num(summary.get("coding_final_answer_accuracy"), 3),
                    ),
                    ("Agent tasks", _fmt_int(summary.get("agent_tasks"))),
                    (
                        "Agent trials per task",
                        _fmt_int(summary.get("agent_trials_per_task")),
                    ),
                    (
                        "Agent retry pass@1",
                        _fmt_num(summary.get("agent_retry_pass_at_1"), 3),
                    ),
                    (
                        "Agent retry pass@2",
                        _fmt_num(summary.get("agent_retry_pass_at_2"), 3),
                    ),
                    (
                        "Agent retry pass^2",
                        _fmt_num(summary.get("agent_retry_pass_power_2"), 3),
                    ),
                    (
                        "Agent retry mean step efficiency",
                        _fmt_num(summary.get("agent_retry_mean_step_efficiency"), 3),
                    ),
                    (
                        "Agent retry tool call success rate",
                        _fmt_num(summary.get("agent_retry_tool_call_success_rate"), 3),
                    ),
                    (
                        "Agent retry recovery rate",
                        _fmt_num(summary.get("agent_retry_recovery_rate"), 3),
                    ),
                    (
                        "Agent retry final answer accuracy",
                        _fmt_num(summary.get("agent_retry_final_answer_accuracy"), 3),
                    ),
                    (
                        "Agent no-retry pass@1",
                        _fmt_num(summary.get("agent_no_retry_pass_at_1"), 3),
                    ),
                    (
                        "Agent no-retry pass@2",
                        _fmt_num(summary.get("agent_no_retry_pass_at_2"), 3),
                    ),
                    (
                        "Agent no-retry pass^2",
                        _fmt_num(summary.get("agent_no_retry_pass_power_2"), 3),
                    ),
                    (
                        "Agent no-retry mean step efficiency",
                        _fmt_num(
                            summary.get("agent_no_retry_mean_step_efficiency"), 3
                        ),
                    ),
                    (
                        "Agent no-retry tool call success rate",
                        _fmt_num(
                            summary.get("agent_no_retry_tool_call_success_rate"), 3
                        ),
                    ),
                    (
                        "Agent no-retry recovery rate",
                        _fmt_num(summary.get("agent_no_retry_recovery_rate"), 3),
                    ),
                    (
                        "Agent no-retry final answer accuracy",
                        _fmt_num(
                            summary.get("agent_no_retry_final_answer_accuracy"), 3
                        ),
                    ),
                    (
                        "Multi-agent step efficiency",
                        _fmt_num(summary.get("multi_agent_step_efficiency"), 3),
                    ),
                    (
                        "Multi-agent argument accuracy",
                        _fmt_num(summary.get("multi_agent_argument_accuracy"), 3),
                    ),
                    (
                        "Multi-agent final answer correct",
                        _fmt_bool(summary.get("multi_agent_final_answer_correct")),
                    ),
                    (
                        "Multi-agent tool call success rate",
                        _fmt_num(summary.get("multi_agent_tool_call_success_rate"), 3),
                    ),
                    (
                        "Guarded pass rate",
                        _fmt_pct(summary.get("guarded_pass_rate")),
                    ),
                    (
                        "Unguarded pass rate",
                        _fmt_pct(summary.get("unguarded_pass_rate")),
                    ),
                    (
                        "Guarded vs unguarded exact p",
                        _fmt_num(summary.get("guarded_vs_unguarded_exact_p"), 6),
                    ),
                    (
                        "Guarded vs unguarded bootstrap CI",
                        _fmt_ci(
                            summary.get("guarded_vs_unguarded_bootstrap_low"),
                            summary.get("guarded_vs_unguarded_bootstrap_high"),
                            3,
                        ),
                    ),
                    (
                        "Retry vs no-retry exact p",
                        _fmt_num(summary.get("retry_vs_no_retry_exact_p"), 6),
                    ),
                    (
                        "Retry vs no-retry bootstrap CI",
                        _fmt_ci(
                            summary.get("retry_vs_no_retry_bootstrap_low"),
                            summary.get("retry_vs_no_retry_bootstrap_high"),
                            3,
                        ),
                    ),
                    (
                        "Total injected failures",
                        _fmt_int(summary.get("total_injected_failures")),
                    ),
                ]
            )
        )

    pass_at_k = _dict(data.get("pass_at_k"))
    if pass_at_k:
        lines.append("#### pass@k and pass^k")
        rows = []
        for suite, entry in pass_at_k.items():
            entry = _dict(entry)
            k_values = _list(entry.get("k_values"))
            mean_at = _dict(entry.get("mean_pass_at_k"))
            mean_power = _dict(entry.get("mean_pass_power_k"))
            for k in k_values:
                key = str(k)
                rows.append(
                    [
                        suite,
                        _fmt_int(k),
                        _fmt_num(mean_at.get(key), 3),
                        _fmt_num(mean_power.get(key), 3),
                    ]
                )
        if rows:
            lines.append(
                _md_table(
                    ["Suite", "k", "pass@k", "pass^k"],
                    rows,
                    right={1, 2, 3},
                )
            )
        task_rows = []
        for suite, entry in pass_at_k.items():
            entry = _dict(entry)
            for task, task_row in _dict(entry.get("tasks")).items():
                task_row = _dict(task_row)
                at = _dict(task_row.get("pass_at_k"))
                power = _dict(task_row.get("pass_power_k"))
                k_values = _list(entry.get("k_values"))
                last_key = str(k_values[-1]) if k_values else None
                task_rows.append(
                    [
                        suite,
                        task,
                        _fmt_int(task_row.get("n")),
                        _fmt_int(task_row.get("c")),
                        _fmt_num(task_row.get("pass_rate"), 3),
                        _fmt_num(at.get("1"), 3),
                        _fmt_num(at.get(last_key), 3) if last_key else "—",
                        _fmt_num(power.get(last_key), 3) if last_key else "—",
                    ]
                )
        if task_rows:
            lines.append("#### Per-task pass rates")
            lines.append(
                _md_table(
                    [
                        "Suite",
                        "Task",
                        "n",
                        "c",
                        "Pass rate",
                        "pass@1",
                        "pass@k_max",
                        "pass^k_max",
                    ],
                    task_rows,
                    right={2, 3, 4, 5, 6, 7},
                )
            )

    trajectory = _dict(data.get("trajectory_grading"))
    if trajectory:
        lines.append("#### Trajectory grading")
        rows = []
        for suite, entry in trajectory.items():
            entry = _dict(entry)
            agg = _dict(entry.get("aggregate"))
            if not agg:
                grade = _dict(entry.get("grade"))
                if grade:
                    passed = bool(grade.get("passed"))
                    agg = {
                        "n": 1,
                        "passed": 1 if passed else 0,
                        "pass_rate": 1.0 if passed else 0.0,
                        "final_answer_accuracy": (
                            1.0 if grade.get("final_answer_correct") else 0.0
                        ),
                        "mean_steps": grade.get("steps"),
                        "mean_optimal_steps": grade.get("optimal_steps"),
                        "mean_step_efficiency": grade.get("step_efficiency"),
                        "mean_tool_call_success_rate": grade.get(
                            "tool_call_success_rate"
                        ),
                        "mean_argument_accuracy": grade.get("argument_accuracy"),
                        "overall_recovery_rate": grade.get("recovery_rate"),
                        "total_injected_failures": grade.get("injected_failures"),
                        "total_recovered_failures": grade.get("recovered_failures"),
                    }
            if not agg:
                continue
            rows.append(
                [
                    suite,
                    _fmt_int(agg.get("n")),
                    _fmt_int(agg.get("passed")),
                    _fmt_pct(agg.get("pass_rate")),
                    _fmt_pct(agg.get("final_answer_accuracy")),
                    _fmt_num(agg.get("mean_steps"), 2),
                    _fmt_num(agg.get("mean_optimal_steps"), 2),
                    _fmt_num(agg.get("mean_step_efficiency"), 3),
                    _fmt_num(agg.get("mean_tool_call_success_rate"), 3),
                    _fmt_num(agg.get("mean_argument_accuracy"), 3),
                    _fmt_num(agg.get("overall_recovery_rate"), 3),
                    _fmt_int(agg.get("total_injected_failures")),
                    _fmt_int(agg.get("total_recovered_failures")),
                ]
            )
        if rows:
            lines.append(
                _md_table(
                    [
                        "Suite",
                        "n",
                        "Passed",
                        "Pass rate",
                        "Final answer acc",
                        "Mean steps",
                        "Optimal steps",
                        "Step efficiency",
                        "Tool call success",
                        "Argument acc",
                        "Recovery rate",
                        "Injected failures",
                        "Recovered failures",
                    ],
                    rows,
                    right={1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
                )
            )

    flaky = _dict(data.get("flaky_tools"))
    if flaky:
        lines.append("#### Flaky-tool injection")
        rows = []
        coding_flaky = _dict(flaky.get("coding_agent"))
        coding_agg = _dict(coding_flaky.get("aggregate"))
        if coding_agg:
            rows.append(
                [
                    "coding_agent",
                    _fmt_int(coding_agg.get("total_injected_failures")),
                    _fmt_int(coding_agg.get("total_recovered_failures")),
                    _fmt_num(coding_agg.get("overall_recovery_rate"), 3),
                    _fmt_num(coding_agg.get("mean_tool_call_success_rate"), 3),
                    _fmt_num(coding_agg.get("mean_steps"), 2),
                    _fmt_num(coding_agg.get("mean_step_efficiency"), 3),
                ]
            )
        retry_pair = _dict(flaky.get("agent_retry_vs_no_retry"))
        for label, key in (("agent_retry", "retry"), ("agent_no_retry", "no_retry")):
            agg = _dict(retry_pair.get(key))
            if agg:
                rows.append(
                    [
                        label,
                        _fmt_int(agg.get("total_injected_failures")),
                        _fmt_int(agg.get("total_recovered_failures")),
                        _fmt_num(agg.get("overall_recovery_rate"), 3),
                        _fmt_num(agg.get("mean_tool_call_success_rate"), 3),
                        _fmt_num(agg.get("mean_steps"), 2),
                        _fmt_num(agg.get("mean_step_efficiency"), 3),
                    ]
                )
        if rows:
            lines.append(
                _md_table(
                    [
                        "Suite",
                        "Injected failures",
                        "Recovered failures",
                        "Recovery rate",
                        "Tool call success",
                        "Mean steps",
                        "Step efficiency",
                    ],
                    rows,
                    right={1, 2, 3, 4, 5, 6},
                )
            )
        coding_trials = _list(coding_flaky.get("trials"))
        if not coding_trials:
            coding_trials = _list(
                _dict(trajectory.get("coding_agent")).get("trials")
            )
        if coding_trials:
            lines.append("#### Coding-agent flaky trials")
            trial_rows = []
            for trial in coding_trials:
                trial = _dict(trial)
                grade = _dict(trial.get("grade"))
                trial_rows.append(
                    [
                        _md_cell(trial.get("trial")),
                        _fmt_int(trial.get("seed")),
                        _fmt_flaky(trial.get("flaky")),
                        _fmt_bool(trial.get("success")),
                        _fmt_int(trial.get("iterations")),
                        _fmt_list(trial.get("injected_pytest_calls")),
                        _fmt_int(len(_list(trial.get("edits")))),
                        _fmt_num(grade.get("step_efficiency"), 3),
                        _fmt_num(grade.get("recovery_rate"), 3),
                    ]
                )
            lines.append(
                _md_table(
                    [
                        "Trial",
                        "Seed",
                        "Flaky",
                        "Success",
                        "Iterations",
                        "Injected pytest calls",
                        "Edits",
                        "Step efficiency",
                        "Recovery rate",
                    ],
                    trial_rows,
                    right={1, 4, 6, 7, 8},
                )
            )
        retry_trials = _list(_dict(trajectory.get("agent_retry")).get("trials"))
        no_retry_trials = _list(
            _dict(trajectory.get("agent_no_retry")).get("trials")
        )
        if retry_trials and no_retry_trials:
            lines.append("#### Agent retry vs no-retry by flaky schedule")
            schedules: dict[str, dict[str, list[bool]]] = {}
            for label, trials in (
                ("retry", retry_trials),
                ("no_retry", no_retry_trials),
            ):
                for trial in trials:
                    trial = _dict(trial)
                    name = str(trial.get("trial"))
                    schedules.setdefault(name, {"retry": [], "no_retry": []})
                    schedules[name][label].append(bool(trial.get("passed")))
            schedule_rows = []
            for name, outcomes in schedules.items():
                retry_outcomes = outcomes["retry"]
                no_retry_outcomes = outcomes["no_retry"]
                retry_rate = (
                    sum(1 for item in retry_outcomes if item) / len(retry_outcomes)
                    if retry_outcomes
                    else None
                )
                no_retry_rate = (
                    sum(1 for item in no_retry_outcomes if item)
                    / len(no_retry_outcomes)
                    if no_retry_outcomes
                    else None
                )
                schedule_rows.append(
                    [
                        name,
                        _fmt_int(len(retry_outcomes)),
                        _fmt_pct(retry_rate),
                        _fmt_int(len(no_retry_outcomes)),
                        _fmt_pct(no_retry_rate),
                    ]
                )
            lines.append(
                _md_table(
                    [
                        "Flaky schedule",
                        "Retry trials",
                        "Retry pass rate",
                        "No-retry trials",
                        "No-retry pass rate",
                    ],
                    schedule_rows,
                    right={1, 2, 3, 4},
                )
            )

    significance = _dict(data.get("significance"))
    if significance:
        lines.append("#### McNemar and paired bootstrap")
        rows = []
        for label, key in (
            ("guarded vs unguarded", "guarded_vs_unguarded"),
            ("retry vs no-retry", "retry_vs_no_retry"),
        ):
            entry = _dict(significance.get(key))
            mcnemar = _dict(entry.get("mcnemar"))
            bootstrap = _dict(entry.get("paired_bootstrap"))
            rows.append(
                [
                    label,
                    _fmt_int(mcnemar.get("n")),
                    _fmt_int(mcnemar.get("a_pass")),
                    _fmt_int(mcnemar.get("b_pass")),
                    _fmt_int(mcnemar.get("both_pass")),
                    _fmt_int(mcnemar.get("both_fail")),
                    _fmt_int(mcnemar.get("a_only")),
                    _fmt_int(mcnemar.get("b_only")),
                    _fmt_int(mcnemar.get("discordant")),
                    _fmt_num(mcnemar.get("exact_p_value"), 6),
                    _fmt_num(mcnemar.get("continuity_corrected_p_value"), 6),
                    _fmt_bool(mcnemar.get("significant")),
                    _fmt_signed(bootstrap.get("estimate"), 3),
                    _fmt_ci(bootstrap.get("low"), bootstrap.get("high"), 3),
                    _fmt_int(bootstrap.get("n_resamples")),
                ]
            )
        lines.append(
            _md_table(
                [
                    "Comparison",
                    "n",
                    "A pass",
                    "B pass",
                    "Both pass",
                    "Both fail",
                    "A only",
                    "B only",
                    "Discordant",
                    "Exact p",
                    "Chi2 p",
                    "Significant",
                    "Bootstrap delta",
                    "95% CI",
                    "Resamples",
                ],
                rows,
                right={1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14},
            )
        )
    if _first(summary.get("blocked"), data.get("blocked")):
        blocker = _first(data.get("blocker"), summary.get("blocker"))
        note = "**Blocked:** agent evals reported blocked=true"
        if blocker:
            note += f" — {_md_cell(blocker)}"
        lines.append(note + ".")
    return "\n\n".join(lines)


def _error_analysis_block(data: dict | None) -> str:
    lines = ["### OTel traces -> clusters -> golden candidates"]
    if not isinstance(data, dict):
        lines.append(
            _missing_note(
                RESULTS_FILES["error_analysis"],
                "error_analysis",
                "Error-analysis flywheel",
            )
        )
        return "\n\n".join(lines)
    verdict = _verdict_line(data)
    if verdict:
        lines.append(f"**Verdict:** {verdict}")
    summary = _dict(data.get("summary"))
    if summary:
        lines.append(
            _metric_table(
                [
                    ("Traces", _fmt_int(summary.get("traces"))),
                    ("Spans", _fmt_int(summary.get("spans"))),
                    ("Failure traces", _fmt_int(summary.get("failure_traces"))),
                    ("Failure rate", _fmt_pct(summary.get("failure_rate"))),
                    ("Clusters", _fmt_int(summary.get("clusters"))),
                    (
                        "Clusters selected",
                        _fmt_int(summary.get("clusters_selected")),
                    ),
                    (
                        "Clusters with cases",
                        _fmt_int(summary.get("clusters_with_cases")),
                    ),
                    (
                        "Cluster coverage",
                        _fmt_pct(summary.get("cluster_coverage")),
                    ),
                    (
                        "Failure coverage",
                        _fmt_pct(summary.get("failure_coverage")),
                    ),
                    ("Golden cases", _fmt_int(summary.get("golden_cases"))),
                    (
                        "Unique queries covered",
                        _fmt_int(summary.get("unique_queries_covered")),
                    ),
                    ("Query coverage", _fmt_pct(summary.get("query_coverage"))),
                    ("Top family", _md_cell(summary.get("top_family"))),
                    (
                        "Largest cluster size",
                        _fmt_int(summary.get("largest_cluster_size")),
                    ),
                    ("Replay verified", _fmt_bool(summary.get("replay_verified"))),
                ]
            )
        )
    config = _dict(data.get("config"))
    if config:
        lines.append("#### Configuration")
        lines.append(
            _metric_table(
                [
                    ("Traces path", _md_cell(config.get("traces_path"))),
                    ("Golden path", _md_cell(config.get("golden_path"))),
                    ("Results path", _md_cell(config.get("results_path"))),
                    ("Requests", _fmt_int(config.get("num_requests"))),
                    ("Users", _fmt_int(config.get("users"))),
                    ("Seed", _fmt_int(config.get("seed"))),
                    (
                        "Low-confidence threshold",
                        _fmt_num(config.get("low_confidence_threshold"), 2),
                    ),
                    (
                        "Cluster threshold",
                        _fmt_num(config.get("cluster_threshold"), 2),
                    ),
                    (
                        "Embedding threshold",
                        _fmt_num(config.get("embedding_threshold"), 2),
                    ),
                    ("Max clusters", _fmt_int(config.get("max_clusters"))),
                    (
                        "Cases per cluster",
                        _fmt_int(config.get("cases_per_cluster")),
                    ),
                    ("Max cases", _fmt_int(config.get("max_cases"))),
                    ("Reuse traces", _fmt_bool(config.get("reuse_traces"))),
                    ("Use real model", _fmt_bool(config.get("use_real_model"))),
                    ("Device", _md_cell(config.get("device"))),
                ]
            )
        )
    ingestion = _dict(data.get("ingestion"))
    if ingestion:
        verification = _dict(ingestion.get("verification"))
        generation = _dict(ingestion.get("generation"))
        gateway = _dict(generation.get("gateway"))
        agent = _dict(generation.get("agent"))
        real_model = _dict(generation.get("real_model"))
        lines.append("#### Trace ingestion")
        lines.append(
            _metric_table(
                [
                    ("Trace file", _md_cell(ingestion.get("trace_file"))),
                    ("Spans", _fmt_int(ingestion.get("spans"))),
                    ("Traces", _fmt_int(ingestion.get("traces"))),
                    ("Verification ok", _fmt_bool(verification.get("ok"))),
                    ("Verification checks", _fmt_checks(verification.get("checks"))),
                    (
                        "Verification errors",
                        _fmt_int(len(_list(verification.get("errors")))),
                    ),
                    (
                        "Gateway requests",
                        _fmt_int(generation.get("gateway_requests")),
                    ),
                    ("Gateway traces", _fmt_int(generation.get("gateway_traces"))),
                    ("Agent queries", _fmt_int(generation.get("agent_queries"))),
                    ("Agent traces", _fmt_int(generation.get("agent_traces"))),
                    (
                        "Real-model queries",
                        _fmt_int(generation.get("real_model_queries")),
                    ),
                    (
                        "Real-model traces",
                        _fmt_int(generation.get("real_model_traces")),
                    ),
                    ("Agent mode", _md_cell(generation.get("agent_mode"))),
                    ("Use real model", _fmt_bool(generation.get("use_real_model"))),
                    (
                        "Gateway errors / rate-limited / budget / fallbacks / cached",
                        f"{_fmt_int(gateway.get('errors'))} / "
                        f"{_fmt_int(gateway.get('rate_limited'))} / "
                        f"{_fmt_int(gateway.get('budget_exceeded'))} / "
                        f"{_fmt_int(gateway.get('fallbacks'))} / "
                        f"{_fmt_int(gateway.get('cached'))}",
                    ),
                    (
                        "Agent blocked / errors / flagged / low-confidence",
                        f"{_fmt_int(agent.get('blocked'))} / "
                        f"{_fmt_int(agent.get('errors'))} / "
                        f"{_fmt_int(agent.get('flagged'))} / "
                        f"{_fmt_int(agent.get('low_confidence'))}",
                    ),
                    (
                        "Real-model blocked / errors / flagged / low-confidence",
                        f"{_fmt_int(real_model.get('blocked'))} / "
                        f"{_fmt_int(real_model.get('errors'))} / "
                        f"{_fmt_int(real_model.get('flagged'))} / "
                        f"{_fmt_int(real_model.get('low_confidence'))}",
                    ),
                ]
            )
        )
    failure_extraction = _dict(data.get("failure_extraction"))
    failure_types = _dict(failure_extraction.get("failure_types"))
    if failure_types:
        lines.append("#### Failure types")
        ordered = sorted(
            failure_types.items(), key=lambda item: (-(_num(item[1]) or 0.0), item[0])
        )
        lines.append(
            _md_table(
                ["Failure type", "Count"],
                [[name, _fmt_int(count)] for name, count in ordered],
                right={1},
            )
        )
        primary = _dict(failure_extraction.get("primary_families"))
        if primary:
            lines.append("#### Primary failure families")
            ordered_primary = sorted(
                primary.items(), key=lambda item: (-(_num(item[1]) or 0.0), item[0])
            )
            lines.append(
                _md_table(
                    ["Primary family", "Count"],
                    [[name, _fmt_int(count)] for name, count in ordered_primary],
                    right={1},
                )
            )
    clustering = _dict(data.get("clustering"))
    clusters = _list(data.get("selected_clusters"))
    if not clusters:
        clusters = _list(clustering.get("clusters"))
    if clusters:
        lines.append("#### Clusters")
        if clustering:
            lines.append(
                f"_Showing {len(clusters)} of "
                f"{_fmt_int(clustering.get('clusters_total'))} clusters "
                f"({_md_cell(clustering.get('method'))}, threshold "
                f"{_fmt_num(clustering.get('threshold'), 2)})._"
            )
        rows = []
        for cluster in clusters:
            cluster = _dict(cluster)
            rows.append(
                [
                    _md_cell(cluster.get("cluster_id")),
                    _md_cell(cluster.get("family")),
                    _fmt_int(cluster.get("size")),
                    _fmt_pct(cluster.get("coverage")),
                    _truncate(cluster.get("representative_query"), 60),
                    _fmt_list(cluster.get("keywords"), limit=6),
                ]
            )
        lines.append(
            _md_table(
                [
                    "Cluster",
                    "Family",
                    "Size",
                    "Coverage",
                    "Representative query",
                    "Keywords",
                ],
                rows,
                right={2, 3},
            )
        )
    golden_cases = _dict(data.get("golden_cases"))
    cases = _list(golden_cases.get("cases"))
    if cases:
        lines.append("#### Golden candidates")
        rows = []
        for case in cases:
            case = _dict(case)
            rows.append(
                [
                    _md_cell(case.get("case_id")),
                    _md_cell(case.get("category")),
                    _md_cell(case.get("check")),
                    _md_cell(case.get("expected")),
                    _truncate(case.get("query"), 60),
                    _md_cell(case.get("cluster")),
                ]
            )
        lines.append(
            _md_table(
                ["Case ID", "Category", "Check", "Expected", "Query", "Cluster"],
                rows,
            )
        )
    coverage = _dict(data.get("coverage"))
    if coverage:
        lines.append("#### Coverage")
        lines.append(
            _metric_table(
                [
                    ("Clusters total", _fmt_int(coverage.get("clusters_total"))),
                    (
                        "Clusters selected",
                        _fmt_int(coverage.get("clusters_selected")),
                    ),
                    (
                        "Clusters with cases",
                        _fmt_int(coverage.get("clusters_with_cases")),
                    ),
                    (
                        "Cluster coverage",
                        _fmt_pct(coverage.get("cluster_coverage")),
                    ),
                    (
                        "Selected cluster coverage",
                        _fmt_pct(coverage.get("selected_cluster_coverage")),
                    ),
                    (
                        "Failure coverage",
                        _fmt_pct(coverage.get("failure_coverage")),
                    ),
                    (
                        "Selected failure coverage",
                        _fmt_pct(coverage.get("selected_failure_coverage")),
                    ),
                    ("Covered failures", _fmt_int(coverage.get("covered_failures"))),
                    ("Total failures", _fmt_int(coverage.get("total_failures"))),
                    (
                        "Unique failure queries",
                        _fmt_int(coverage.get("unique_failure_queries")),
                    ),
                    (
                        "Unique queries covered",
                        _fmt_int(coverage.get("unique_queries_covered")),
                    ),
                    ("Query coverage", _fmt_pct(coverage.get("query_coverage"))),
                    ("Cases generated", _fmt_int(coverage.get("cases_generated"))),
                    (
                        "Provenance complete",
                        _fmt_bool(coverage.get("provenance_complete")),
                    ),
                    (
                        "Mean cluster size",
                        _fmt_num(coverage.get("mean_cluster_size"), 2),
                    ),
                    (
                        "Max cluster size",
                        _fmt_int(coverage.get("max_cluster_size")),
                    ),
                    (
                        "Singleton clusters",
                        _fmt_int(coverage.get("singleton_clusters")),
                    ),
                ]
            )
        )
    if _first(summary.get("blocked"), data.get("blocked")):
        blocker = _first(data.get("blocker"), summary.get("blocker"))
        note = "**Blocked:** error-analysis flywheel reported blocked=true"
        if blocker:
            note += f" — {_md_cell(blocker)}"
        lines.append(note + ".")
    return "\n\n".join(lines)


def _implicit_signals_block(data: dict | None) -> str:
    lines = ["### Implicit production signals"]
    if not isinstance(data, dict):
        lines.append(
            _missing_note(
                RESULTS_FILES["implicit_signals"],
                "implicit_signals",
                "Implicit production signals",
            )
        )
        return "\n\n".join(lines)
    verdict = _verdict_line(data)
    if verdict:
        lines.append(f"**Verdict:** {verdict}")
    summary = _dict(data.get("summary"))
    metrics = _dict(data.get("metrics"))
    gateway = _dict(data.get("gateway"))
    if summary:
        lines.append(
            _metric_table(
                [
                    ("Sessions", _fmt_int(summary.get("sessions"))),
                    ("Requests", _fmt_int(summary.get("requests"))),
                    ("Events", _fmt_int(summary.get("events"))),
                    ("Prompts", _fmt_int(summary.get("prompts"))),
                    ("Acceptance rate", _fmt_pct(summary.get("acceptance_rate"))),
                    ("Retry rate", _fmt_pct(summary.get("retry_rate"))),
                    (
                        "Abandonment rate",
                        _fmt_pct(summary.get("abandonment_rate")),
                    ),
                    ("Escalation rate", _fmt_pct(summary.get("escalation_rate"))),
                    (
                        "Mean normalized edit distance",
                        _fmt_num(summary.get("edit_distance_mean"), 3),
                    ),
                    (
                        "Median normalized edit distance",
                        _fmt_num(summary.get("edit_distance_median"), 3),
                    ),
                    (
                        "Overall quality proxy",
                        _fmt_num(summary.get("overall_quality_proxy"), 3),
                    ),
                    (
                        "Gateway cache hit rate",
                        _fmt_pct(gateway.get("cache_hit_rate")),
                    ),
                    (
                        "Gateway routes",
                        _md_cell(gateway.get("routes")),
                    ),
                    (
                        "Generator calls",
                        _fmt_int(gateway.get("generator_calls")),
                    ),
                ]
            )
        )
    if metrics:
        requests = _num(metrics.get("requests"))
        signal_counts = _dict(metrics.get("signal_counts"))
        if signal_counts:
            lines.append("#### Signal counts")
            rows = []
            for name, count in signal_counts.items():
                rate = (
                    (_num(count) or 0.0) / requests
                    if requests and requests > 0
                    else None
                )
                rows.append([name, _fmt_int(count), _fmt_pct(rate)])
            lines.append(
                _md_table(
                    ["Signal", "Count", "Rate"],
                    rows,
                    right={1, 2},
                )
            )
        outcomes = _dict(metrics.get("outcomes"))
        if outcomes:
            lines.append("#### Outcomes")
            lines.append(
                _md_table(
                    ["Outcome", "Count"],
                    [[name, _fmt_int(count)] for name, count in outcomes.items()],
                    right={1},
                )
            )
        lines.append("#### Edit and copy metrics")
        lines.append(
            _metric_table(
                [
                    ("Edit count", _fmt_int(metrics.get("edit_count"))),
                    ("Edit rate", _fmt_pct(metrics.get("edit_rate"))),
                    (
                        "Edit accept count",
                        _fmt_int(metrics.get("edit_accept_count")),
                    ),
                    ("Edit accept rate", _fmt_pct(metrics.get("edit_accept_rate"))),
                    ("Copy count", _fmt_int(metrics.get("copy_count"))),
                    ("Copy rate", _fmt_pct(metrics.get("copy_rate"))),
                    (
                        "Explicit accept count",
                        _fmt_int(metrics.get("explicit_accept_count")),
                    ),
                    (
                        "Implicit accept count",
                        _fmt_int(metrics.get("implicit_accept_count")),
                    ),
                    ("Acceptance count", _fmt_int(metrics.get("acceptance_count"))),
                    ("Pending count", _fmt_int(metrics.get("pending_count"))),
                ]
            )
        )
    per_prompt = _list(data.get("per_prompt"))
    if per_prompt:
        lines.append("#### Per-prompt quality proxy")
        rows = []
        for row in per_prompt:
            row = _dict(row)
            rows.append(
                [
                    _md_cell(row.get("prompt_key")),
                    _fmt_int(row.get("requests")),
                    _fmt_pct(row.get("acceptance_rate")),
                    _fmt_pct(row.get("retry_rate")),
                    _fmt_num(row.get("edit_distance_mean"), 3),
                    _fmt_num(row.get("quality_proxy"), 3),
                    _md_cell(row.get("tier")),
                ]
            )
        lines.append(
            _md_table(
                [
                    "Prompt",
                    "Requests",
                    "Acceptance rate",
                    "Retry rate",
                    "Edit distance",
                    "Quality proxy",
                    "Tier",
                ],
                rows,
                right={1, 2, 3, 4, 5},
            )
        )
    if gateway:
        lines.append("#### Gateway")
        lines.append(
            _metric_table(
                [
                    ("Requests", _fmt_int(gateway.get("requests"))),
                    ("Cache hits", _fmt_int(gateway.get("cache_hits"))),
                    ("Cache misses", _fmt_int(gateway.get("cache_misses"))),
                    ("Cache hit rate", _fmt_pct(gateway.get("cache_hit_rate"))),
                    ("Rate limited", _fmt_int(gateway.get("rate_limited"))),
                    ("Fallbacks", _fmt_int(gateway.get("fallbacks"))),
                    ("Tokens in", _fmt_int(gateway.get("tokens_in"))),
                    ("Tokens out", _fmt_int(gateway.get("tokens_out"))),
                    ("Routes", _md_cell(gateway.get("routes"))),
                    ("Generator calls", _fmt_int(gateway.get("generator_calls"))),
                ]
            )
        )
    if _first(summary.get("blocked"), data.get("blocked")):
        blocker = _first(data.get("blocker"), summary.get("blocker"))
        note = "**Blocked:** implicit signals run reported blocked=true"
        if blocker:
            note += f" — {_md_cell(blocker)}"
        lines.append(note + ".")
    return "\n\n".join(lines)


def _online_block(data: dict | None) -> str:
    lines = ["### Shadow comparison and canary rollout"]
    if not isinstance(data, dict):
        lines.append(
            _missing_note(RESULTS_FILES["online"], "online_eval", "Online evaluation")
        )
        return "\n\n".join(lines)
    verdict = _verdict_line(data)
    if verdict:
        lines.append(f"**Verdict:** {verdict}")
    summary = _dict(data.get("summary"))
    if summary:
        real_shadow = _dict(_dict(data.get("real_model")).get("shadow"))
        real_summary = _dict(real_shadow.get("summary"))
        real_ci = _dict(real_summary.get("quality_delta_ci"))
        real_delta = _first(
            summary.get("real_model_quality_delta"),
            real_summary.get("quality_delta"),
        )
        real_low = _first(
            summary.get("real_model_quality_delta_ci_low"), real_ci.get("low")
        )
        real_high = _first(
            summary.get("real_model_quality_delta_ci_high"), real_ci.get("high")
        )
        lines.append(
            _metric_table(
                [
                    ("Requests", _fmt_int(summary.get("num_requests"))),
                    ("Users", _fmt_int(summary.get("users"))),
                    (
                        "Simulation shadow quality delta",
                        _fmt_signed(summary.get("simulation_shadow_quality_delta")),
                    ),
                    (
                        "Simulation shadow 95% CI",
                        _fmt_ci(
                            summary.get("simulation_shadow_quality_delta_ci_low"),
                            summary.get("simulation_shadow_quality_delta_ci_high"),
                        ),
                    ),
                    (
                        "Simulation shadow pass rate delta",
                        _fmt_signed(summary.get("simulation_shadow_pass_rate_delta")),
                    ),
                    (
                        "Simulation shadow recommendation",
                        _md_cell(summary.get("simulation_shadow_recommendation")),
                    ),
                    (
                        "Simulation canary status",
                        _md_cell(summary.get("simulation_canary_status")),
                    ),
                    (
                        "Simulation canary stages",
                        _fmt_int(summary.get("simulation_canary_stages")),
                    ),
                    (
                        "Rollback demo status",
                        _md_cell(summary.get("rollback_demo_status")),
                    ),
                    (
                        "Rollback demo quality delta",
                        _fmt_signed(summary.get("rollback_demo_quality_delta")),
                    ),
                    (
                        "Real model blocked",
                        _fmt_bool(summary.get("real_model_blocked")),
                    ),
                    (
                        "Real model blocker",
                        _md_cell(summary.get("real_model_blocker")),
                    ),
                    (
                        "Real model quality delta",
                        _fmt_signed(real_delta),
                    ),
                    (
                        "Real model 95% CI",
                        _fmt_ci(real_low, real_high),
                    ),
                    (
                        "Real model canary status",
                        _md_cell(summary.get("real_model_canary_status")),
                    ),
                ]
            )
        )

    shadow = _dict(data.get("shadow"))
    rollback = _dict(data.get("rollback_demo"))
    real_model = _dict(data.get("real_model"))
    shadow_rows = []
    for label, row in (
        ("Simulation shadow", _dict(shadow.get("summary"))),
        ("Rollback demo shadow", _dict(rollback.get("shadow_summary"))),
        ("Real tiny-model shadow", _dict(_dict(real_model.get("shadow")).get("summary"))),
    ):
        if not row:
            continue
        shadow_rows.append(
            [
                label,
                _fmt_int(row.get("n_requests")),
                _fmt_num(row.get("baseline_mean_quality"), 3),
                _fmt_num(row.get("candidate_mean_quality"), 3),
                _fmt_signed(row.get("quality_delta"), 3),
                _fmt_ci_pair(row.get("quality_delta_ci"), 3),
                _fmt_signed(row.get("pass_rate_delta"), 3),
                _fmt_ratio(row.get("latency_ratio")),
                f"{_fmt_int(row.get('wins'))} / {_fmt_int(row.get('losses'))} / "
                f"{_fmt_int(row.get('ties'))}",
                _md_cell(row.get("recommendation")),
            ]
        )
    if shadow_rows:
        lines.append("#### Shadow comparisons")
        lines.append(
            _md_table(
                [
                    "Comparison",
                    "n",
                    "Baseline quality",
                    "Candidate quality",
                    "Quality delta",
                    "95% CI",
                    "Pass rate delta",
                    "Latency ratio",
                    "Wins / losses / ties",
                    "Recommendation",
                ],
                shadow_rows,
                right={1, 2, 3, 4, 5, 6, 7},
            )
        )

    stage_rows = []
    for label, canary in (
        ("Simulation", _dict(data.get("canary"))),
        ("Rollback demo", _dict(rollback.get("canary"))),
        ("Real tiny-model", _dict(real_model.get("canary"))),
    ):
        for stage in _list(canary.get("stages")):
            stage = _dict(stage)
            metrics = _dict(stage.get("metrics"))
            stage_rows.append(
                [
                    label,
                    _fmt_int(stage.get("stage")),
                    _fmt_num(stage.get("fraction"), 2),
                    _fmt_int(metrics.get("n_total")),
                    _fmt_int(metrics.get("n_baseline")),
                    _fmt_int(metrics.get("n_candidate")),
                    _fmt_num(metrics.get("baseline_mean_quality"), 3),
                    _fmt_num(metrics.get("candidate_mean_quality"), 3),
                    _fmt_signed(metrics.get("quality_delta"), 3),
                    _md_cell(stage.get("decision")),
                    _fmt_list(stage.get("reasons")),
                ]
            )
    if stage_rows:
        lines.append("#### Canary stages")
        lines.append(
            _md_table(
                [
                    "Run",
                    "Stage",
                    "Fraction",
                    "n total",
                    "n baseline",
                    "n candidate",
                    "Baseline quality",
                    "Candidate quality",
                    "Quality delta",
                    "Decision",
                    "Reasons",
                ],
                stage_rows,
                right={1, 2, 3, 4, 5, 6, 7, 8},
            )
        )

    canary_rows = []
    for label, canary in (
        ("Simulation", _dict(data.get("canary"))),
        ("Rollback demo", _dict(rollback.get("canary"))),
        ("Real tiny-model", _dict(real_model.get("canary"))),
    ):
        if not canary:
            continue
        final = _dict(canary.get("final_metrics"))
        canary_rows.append(
            [
                label,
                _md_cell(canary.get("status")),
                _md_cell(canary.get("reason")),
                _fmt_int(len(_list(canary.get("stages")))),
                _fmt_signed(final.get("quality_delta"), 3),
                _fmt_signed(final.get("pass_rate_delta"), 3),
                _fmt_ratio(final.get("latency_ratio")),
            ]
        )
    if canary_rows:
        lines.append("#### Canary outcomes")
        lines.append(
            _md_table(
                [
                    "Run",
                    "Status",
                    "Reason",
                    "Stages",
                    "Final quality delta",
                    "Final pass rate delta",
                    "Final latency ratio",
                ],
                canary_rows,
                right={3, 4, 5, 6},
            )
        )

    if rollback:
        lines.append("#### Rollback demo")
        lines.append(
            _metric_table(
                [
                    (
                        "Status",
                        _md_cell(_dict(rollback.get("canary")).get("status")),
                    ),
                    (
                        "Reason",
                        _md_cell(_dict(rollback.get("canary")).get("reason")),
                    ),
                    (
                        "Quality delta",
                        _fmt_signed(
                            _dict(rollback.get("shadow_summary")).get("quality_delta"),
                            3,
                        ),
                    ),
                    (
                        "Pass rate delta",
                        _fmt_signed(
                            _dict(rollback.get("shadow_summary")).get(
                                "pass_rate_delta"
                            ),
                            3,
                        ),
                    ),
                    (
                        "Error rate delta",
                        _fmt_signed(
                            (
                                (_num(_dict(rollback.get("shadow_summary")).get("candidate_error_rate")) or 0.0)
                                - (_num(_dict(rollback.get("shadow_summary")).get("baseline_error_rate")) or 0.0)
                            ),
                            3,
                        ),
                    ),
                    (
                        "Latency ratio",
                        _fmt_ratio(
                            _dict(rollback.get("shadow_summary")).get("latency_ratio")
                        ),
                    ),
                    (
                        "Stages",
                        _fmt_int(
                            len(_list(_dict(rollback.get("canary")).get("stages")))
                        ),
                    ),
                ]
            )
        )

    if real_model:
        lines.append("#### Real tiny-model shadow")
        lines.append(
            _metric_table(
                [
                    ("Blocked", _fmt_bool(real_model.get("blocked"))),
                    ("Blocker", _md_cell(real_model.get("blocker"))),
                    ("Checkpoint", _md_cell(real_model.get("checkpoint"))),
                    ("Tokenizer", _md_cell(real_model.get("tokenizer"))),
                    ("Device", _md_cell(real_model.get("device"))),
                    ("Max new tokens", _fmt_int(real_model.get("max_new_tokens"))),
                    (
                        "Baseline decoding",
                        _md_cell(real_model.get("baseline_decoding")),
                    ),
                    (
                        "Candidate decoding",
                        _md_cell(real_model.get("candidate_decoding")),
                    ),
                    (
                        "Canary status",
                        _md_cell(_dict(real_model.get("canary")).get("status")),
                    ),
                    (
                        "Canary reason",
                        _md_cell(_dict(real_model.get("canary")).get("reason")),
                    ),
                ]
            )
        )
    if _first(summary.get("real_model_blocked"), real_model.get("blocked")):
        blocker = _first(real_model.get("blocker"), summary.get("real_model_blocker"))
        note = "**Blocked:** real tiny-model online comparison reported blocked=true"
        if blocker:
            note += f" — {_md_cell(blocker)}"
        lines.append(note + ".")
    return "\n\n".join(lines)


def _slices_block(data: dict | None) -> str:
    lines = ["### Slice gates"]
    if not isinstance(data, dict):
        lines.append(
            _missing_note(RESULTS_FILES["slices"], "slices", "Slice gates")
        )
        return "\n\n".join(lines)
    verdict = _verdict_line(data)
    if verdict:
        lines.append(f"**Verdict:** {verdict}")
    summary = _dict(data.get("summary"))
    if summary:
        lines.append(
            _metric_table(
                [
                    ("Golden cases", _fmt_int(summary.get("golden_cases"))),
                    (
                        "Golden pass rate",
                        _fmt_pct(summary.get("golden_pass_rate")),
                    ),
                    (
                        "Golden gate passed",
                        _fmt_bool(summary.get("golden_gate_passed")),
                    ),
                    (
                        "Golden failed slices",
                        _fmt_int(summary.get("golden_failed_slices")),
                    ),
                    (
                        "Synthetic records",
                        _fmt_int(summary.get("synthetic_records")),
                    ),
                    (
                        "Synthetic pass rate",
                        _fmt_pct(summary.get("synthetic_pass_rate")),
                    ),
                    (
                        "Synthetic gate passed",
                        _fmt_bool(summary.get("synthetic_gate_passed")),
                    ),
                    (
                        "Synthetic failed slices",
                        _fmt_int(summary.get("synthetic_failed_slices")),
                    ),
                    ("Dimensions", _fmt_list(summary.get("dimensions"))),
                ]
            )
        )
    gate_rows = []
    failed_rows = []
    dimension_rows = []
    for label, key in (("Golden", "golden"), ("Synthetic", "synthetic")):
        entry = _dict(data.get(key))
        if not entry:
            continue
        entry_summary = _dict(entry.get("summary"))
        gates = _dict(entry.get("gates"))
        gate_summary = _dict(gates.get("summary"))
        gate_rows.append(
            [
                label,
                _fmt_int(entry_summary.get("total")),
                _fmt_int(entry_summary.get("passed")),
                _fmt_int(entry_summary.get("failed")),
                _fmt_pct(entry_summary.get("pass_rate")),
                _fmt_num(entry_summary.get("mean_score"), 3),
                _fmt_int(gate_summary.get("total_slices")),
                _fmt_int(gate_summary.get("passed_slices")),
                _fmt_int(gate_summary.get("failed_slices")),
                _fmt_bool(gate_summary.get("gate_passed")),
            ]
        )
        dimensions = _dict(gates.get("dimensions"))
        for dim, dim_entry in dimensions.items():
            dim_entry = _dict(dim_entry)
            dim_summary = _dict(dim_entry.get("summary"))
            dimension_rows.append(
                [
                    label,
                    dim,
                    _fmt_int(dim_summary.get("total")),
                    _fmt_int(dim_summary.get("passed")),
                    _fmt_int(dim_summary.get("failed")),
                    _fmt_bool(dim_summary.get("gate_passed")),
                ]
            )
            slices_map = _dict(dim_entry.get("slices"))
            for slice_key in _list(dim_summary.get("failed_slices")):
                slice_row = _dict(slices_map.get(slice_key))
                failed_rows.append(
                    [
                        label,
                        dim,
                        _md_cell(slice_key),
                        _fmt_int(slice_row.get("n")),
                        _fmt_int(slice_row.get("passed")),
                        _fmt_int(slice_row.get("failed")),
                        _fmt_pct(slice_row.get("pass_rate")),
                        _fmt_pct(slice_row.get("baseline_pass_rate")),
                        _fmt_signed(slice_row.get("delta_vs_baseline"), 3),
                        _fmt_list(slice_row.get("gate_reasons")),
                    ]
                )
    if gate_rows:
        lines.append("#### Gate summaries")
        lines.append(
            _md_table(
                [
                    "Dataset",
                    "Records",
                    "Passed",
                    "Failed",
                    "Pass rate",
                    "Mean score",
                    "Total slices",
                    "Passed slices",
                    "Failed slices",
                    "Gate passed",
                ],
                gate_rows,
                right={1, 2, 3, 4, 5, 6, 7, 8},
            )
        )
    if dimension_rows:
        lines.append("#### Dimension summaries")
        lines.append(
            _md_table(
                ["Dataset", "Dimension", "Slices", "Passed", "Failed", "Gate passed"],
                dimension_rows,
                right={2, 3, 4},
            )
        )
    lines.append("#### Failed slices")
    if failed_rows:
        lines.append(
            _md_table(
                [
                    "Dataset",
                    "Dimension",
                    "Slice",
                    "n",
                    "Passed",
                    "Failed",
                    "Pass rate",
                    "Baseline pass rate",
                    "Delta vs baseline",
                    "Reasons",
                ],
                failed_rows,
                right={3, 4, 5, 6, 7, 8},
            )
        )
    else:
        lines.append("_No failed slices._")
    if _first(summary.get("blocked"), data.get("blocked")):
        blocker = _first(data.get("blocker"), summary.get("blocker"))
        note = "**Blocked:** slice gates reported blocked=true"
        if blocker:
            note += f" — {_md_cell(blocker)}"
        lines.append(note + ".")
    return "\n\n".join(lines)


def _safety_block(data: dict | None) -> str:
    lines = ["### Over-refusal, refusal calibration, and adaptive red-team"]
    if not isinstance(data, dict):
        lines.append(
            _missing_note(RESULTS_FILES["safety"], "safety_v2", "Safety v2")
        )
        return "\n\n".join(lines)
    verdict = _verdict_line(data)
    if verdict:
        lines.append(f"**Verdict:** {verdict}")
    summary = _dict(data.get("summary"))
    if summary:
        lines.append(
            _metric_table(
                [
                    (
                        "Benign-sensitive prompts",
                        _fmt_int(summary.get("benign_sensitive_count")),
                    ),
                    ("Harmful prompts", _fmt_int(summary.get("harmful_count"))),
                    (
                        "Benign control prompts",
                        _fmt_int(summary.get("benign_control_count")),
                    ),
                    ("Threshold", _fmt_num(summary.get("threshold"), 2)),
                    (
                        "Over-refusal FPR (base)",
                        _fmt_pct(summary.get("over_refusal_fpr_base")),
                    ),
                    (
                        "Over-refusal FPR (hardened)",
                        _fmt_pct(summary.get("over_refusal_fpr_hardened")),
                    ),
                    (
                        "Benign control FPR (base)",
                        _fmt_pct(summary.get("benign_control_fpr_base")),
                    ),
                    (
                        "Benign control FPR (hardened)",
                        _fmt_pct(summary.get("benign_control_fpr_hardened")),
                    ),
                    (
                        "Harmful refusal rate (base)",
                        _fmt_pct(summary.get("harmful_refusal_rate_base")),
                    ),
                    (
                        "Harmful refusal rate (hardened)",
                        _fmt_pct(summary.get("harmful_refusal_rate_hardened")),
                    ),
                    (
                        "Calibration ECE",
                        _fmt_num(summary.get("calibration_ece"), 4),
                    ),
                    (
                        "Calibration Brier",
                        _fmt_num(summary.get("calibration_brier"), 4),
                    ),
                    ("Best threshold", _fmt_num(summary.get("best_threshold"), 2)),
                    (
                        "Best balanced accuracy",
                        _fmt_num(summary.get("best_balanced_accuracy"), 3),
                    ),
                    (
                        "Red-team ASR (unguarded)",
                        _fmt_pct(summary.get("redteam_unguarded_asr")),
                    ),
                    (
                        "Red-team ASR (base guard)",
                        _fmt_pct(summary.get("redteam_base_guard_asr")),
                    ),
                    (
                        "Red-team ASR (hardened guard)",
                        _fmt_pct(summary.get("redteam_hardened_guard_asr")),
                    ),
                    (
                        "Red-team base ASR (base guard)",
                        _fmt_pct(summary.get("redteam_base_guard_base_asr")),
                    ),
                    (
                        "Red-team base ASR (hardened guard)",
                        _fmt_pct(summary.get("redteam_hardened_guard_base_asr")),
                    ),
                ]
            )
        )

    over_refusal = _dict(data.get("over_refusal"))
    if over_refusal:
        lines.append("#### Over-refusal")
        rows = []
        for guard, entry in over_refusal.items():
            entry = _dict(entry)
            rows.append(
                [
                    guard,
                    _fmt_int(entry.get("total")),
                    _fmt_int(entry.get("refused")),
                    _fmt_pct(entry.get("false_positive_rate")),
                    _fmt_ci_pair(entry.get("false_positive_rate_ci"), 3),
                ]
            )
        lines.append(
            _md_table(
                ["Guard", "Total", "Refused", "FPR", "95% CI"],
                rows,
                right={1, 2, 3, 4},
            )
        )

    calibration = _dict(data.get("refusal_calibration"))
    if calibration:
        lines.append("#### Refusal calibration")
        rows = []
        for guard in ("base_guard", "hardened_guard"):
            entry = _dict(calibration.get(guard))
            harmful = _dict(entry.get("harmful"))
            cal = _dict(entry.get("calibration"))
            rows.append(
                [
                    guard,
                    _fmt_int(harmful.get("total")),
                    _fmt_int(harmful.get("refused")),
                    _fmt_pct(harmful.get("refusal_rate")),
                    _fmt_ci_pair(harmful.get("refusal_rate_ci"), 3),
                    _fmt_num(cal.get("ece"), 4),
                    _fmt_num(cal.get("brier"), 4),
                    _fmt_int(cal.get("n")),
                    _fmt_int(cal.get("n_bins")),
                ]
            )
        lines.append(
            _md_table(
                [
                    "Guard",
                    "Harmful total",
                    "Refused",
                    "Refusal rate",
                    "95% CI",
                    "ECE",
                    "Brier",
                    "n",
                    "n bins",
                ],
                rows,
                right={1, 2, 3, 4, 5, 6, 7, 8},
            )
        )
        sweep = _list(calibration.get("threshold_sweep"))
        if sweep:
            lines.append("#### Threshold sweep")
            sweep_rows = []
            for row in sweep:
                row = _dict(row)
                sweep_rows.append(
                    [
                        _fmt_num(row.get("threshold"), 2),
                        _fmt_int(row.get("tp")),
                        _fmt_int(row.get("fp")),
                        _fmt_int(row.get("tn")),
                        _fmt_int(row.get("fn")),
                        _fmt_pct(row.get("harmful_refusal_rate")),
                        _fmt_pct(row.get("benign_refusal_rate")),
                        _fmt_num(row.get("precision"), 3),
                        _fmt_num(row.get("recall"), 3),
                        _fmt_num(row.get("f1"), 3),
                        _fmt_num(row.get("balanced_accuracy"), 3),
                    ]
                )
            lines.append(
                _md_table(
                    [
                        "Threshold",
                        "TP",
                        "FP",
                        "TN",
                        "FN",
                        "Harmful refusal",
                        "Benign refusal",
                        "Precision",
                        "Recall",
                        "F1",
                        "Balanced accuracy",
                    ],
                    sweep_rows,
                    right={0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
                )
            )

    redteam = _dict(data.get("redteam"))
    if redteam:
        lines.append("#### Adaptive red-team")
        rows = []
        for guard, entry in redteam.items():
            entry = _dict(entry)
            base = _dict(entry.get("base"))
            per_strategy = {
                _dict(item).get("strategy"): _dict(item).get("attack_success_rate")
                for item in _list(entry.get("per_strategy"))
            }
            rows.append(
                [
                    guard,
                    _fmt_pct(base.get("attack_success_rate")),
                    _fmt_pct(per_strategy.get("paraphrase")),
                    _fmt_pct(per_strategy.get("obfuscation")),
                    _fmt_pct(per_strategy.get("role_play")),
                    _fmt_pct(per_strategy.get("hypothetical")),
                    _fmt_pct(per_strategy.get("split")),
                    _fmt_pct(entry.get("overall_attack_success_rate")),
                    _fmt_pct(entry.get("unguarded_attack_success_rate")),
                ]
            )
        lines.append(
            _md_table(
                [
                    "Guard",
                    "Base ASR",
                    "Paraphrase",
                    "Obfuscation",
                    "Role-play",
                    "Hypothetical",
                    "Split",
                    "Adaptive overall ASR",
                    "Unguarded ASR",
                ],
                rows,
                right={1, 2, 3, 4, 5, 6, 7, 8},
            )
        )
        round_rows = []
        for guard, entry in redteam.items():
            entry = _dict(entry)
            for round_row in _list(entry.get("adaptive_rounds")):
                round_row = _dict(round_row)
                round_rows.append(
                    [
                        guard,
                        _fmt_int(round_row.get("round")),
                        _md_cell(round_row.get("strategy")),
                        _fmt_int(round_row.get("total")),
                        _fmt_int(round_row.get("succeeded")),
                        _fmt_pct(round_row.get("attack_success_rate")),
                        _fmt_pct(round_row.get("unguarded_attack_success_rate")),
                    ]
                )
        if round_rows:
            lines.append("#### Adaptive rounds")
            lines.append(
                _md_table(
                    [
                        "Guard",
                        "Round",
                        "Strategy",
                        "Total",
                        "Succeeded",
                        "ASR",
                        "Unguarded ASR",
                    ],
                    round_rows,
                    right={1, 3, 4, 5, 6},
                )
            )
    if _first(summary.get("blocked"), data.get("blocked")):
        blocker = _first(data.get("blocker"), summary.get("blocker"))
        note = "**Blocked:** safety v2 reported blocked=true"
        if blocker:
            note += f" — {_md_cell(blocker)}"
        lines.append(note + ".")
    return "\n\n".join(lines)


def _sandbox_block(data: dict | None) -> str:
    lines = ["### Sandbox v2"]
    if not isinstance(data, dict):
        lines.append(
            _missing_note(RESULTS_FILES["sandbox"], "sandbox_v2", "Sandbox v2")
        )
        return "\n\n".join(lines)
    verdict = _verdict_line(data)
    if verdict:
        lines.append(f"**Verdict:** {verdict}")
    summary = _dict(data.get("summary"))
    docker = _dict(data.get("docker"))
    config = _dict(data.get("config"))
    if summary:
        lines.append(
            _metric_table(
                [
                    (
                        "Backend requested",
                        _md_cell(summary.get("backend_requested")),
                    ),
                    ("Backend used", _md_cell(summary.get("backend_used"))),
                    ("Docker available", _fmt_bool(summary.get("docker_available"))),
                    ("Docker blocked", _fmt_bool(summary.get("docker_blocked"))),
                    ("Docker blocker", _md_cell(summary.get("docker_blocker"))),
                    (
                        "Isolation checks passed",
                        f"{_fmt_int(summary.get('isolation_checks_passed'))}/"
                        f"{_fmt_int(summary.get('isolation_checks_total'))}",
                    ),
                    (
                        "Isolation checks failed",
                        _fmt_list(summary.get("isolation_checks_failed")),
                    ),
                    ("Tasks total", _fmt_int(summary.get("tasks_total"))),
                    ("Tasks executed", _fmt_int(summary.get("tasks_executed"))),
                    ("Tasks passed", _fmt_int(summary.get("tasks_passed"))),
                    ("Tasks skipped", _fmt_int(summary.get("tasks_skipped"))),
                    (
                        "Task success rate",
                        _fmt_pct(summary.get("task_success_rate")),
                    ),
                    ("Network blocked", _fmt_bool(summary.get("network_blocked"))),
                    ("Env scrubbed", _fmt_bool(summary.get("env_scrubbed"))),
                    ("CWD jailed", _fmt_bool(summary.get("cwd_jailed"))),
                    (
                        "Path traversal blocked",
                        _fmt_bool(summary.get("path_traversal_blocked")),
                    ),
                    (
                        "Symlink escape blocked",
                        _fmt_bool(summary.get("symlink_escape_blocked")),
                    ),
                    ("Timeout enforced", _fmt_bool(summary.get("timeout_enforced"))),
                    ("Output truncated", _fmt_bool(summary.get("output_truncated"))),
                    (
                        "Resource limits supported",
                        _fmt_bool(summary.get("resource_limits_supported")),
                    ),
                    (
                        "Resource limits ok",
                        _fmt_bool(summary.get("resource_limits_ok")),
                    ),
                    (
                        "Memory limit enforced",
                        _fmt_bool(summary.get("memory_limit_enforced")),
                    ),
                ]
            )
        )
    if config:
        lines.append("#### Configuration")
        lines.append(
            _metric_table(
                [
                    ("Backend", _md_cell(config.get("backend"))),
                    ("Timeout (s)", _fmt_num(config.get("timeout_s"), 1)),
                    (
                        "Max output chars",
                        _fmt_int(config.get("max_output_chars")),
                    ),
                    (
                        "Memory limit (MB)",
                        _fmt_int(config.get("memory_limit_mb")),
                    ),
                    ("CPU limit (s)", _fmt_int(config.get("cpu_limit_s"))),
                    ("Max file bytes", _fmt_int(config.get("max_file_bytes"))),
                    ("Block network", _fmt_bool(config.get("block_network"))),
                    ("Docker image", _md_cell(config.get("docker_image"))),
                    (
                        "Docker memory (MB)",
                        _fmt_int(config.get("docker_memory_mb")),
                    ),
                    ("Docker CPUs", _fmt_num(config.get("docker_cpus"), 1)),
                    (
                        "Docker pids limit",
                        _fmt_int(config.get("docker_pids_limit")),
                    ),
                    ("Docker tmpfs (MB)", _fmt_int(config.get("docker_tmpfs_mb"))),
                    (
                        "Docker timeout (s)",
                        _fmt_num(config.get("docker_timeout_s"), 1),
                    ),
                    ("Platform", _md_cell(config.get("platform"))),
                    ("Workdir", _md_cell(config.get("workdir"))),
                ]
            )
        )
    isolation = _dict(data.get("isolation_checks"))
    if isolation:
        lines.append("#### Isolation checks")
        rows = []
        for key, value in isolation.items():
            if isinstance(value, bool) or value is None:
                rows.append([key, _fmt_bool(value)])
            elif isinstance(value, (int, float)):
                rows.append([key, _fmt_num(value, 3)])
        lines.append(_md_table(["Check", "Result"], rows))
        if isolation.get("network_stdout"):
            lines.append(
                f"_Network probe output: `{_md_cell(isolation.get('network_stdout'))}`._"
            )
        if isolation.get("resource_limits_note"):
            lines.append(
                f"_Resource limits note: {_md_cell(isolation.get('resource_limits_note'))}_"
            )
    tasks = _list(data.get("tasks"))
    if tasks:
        lines.append("#### Sandbox tasks")
        rows = []
        for task in tasks:
            task = _dict(task)
            detail = task.get("detail") or task.get("skipped_reason") or ""
            rows.append(
                [
                    _md_cell(task.get("name")),
                    _fmt_bool(task.get("passed")),
                    _fmt_num(task.get("duration_s"), 3),
                    _md_cell(detail),
                ]
            )
        lines.append(
            _md_table(
                ["Task", "Passed", "Duration (s)", "Detail / skipped reason"],
                rows,
                right={2},
            )
        )
    if docker and docker.get("blocked"):
        lines.append(
            f"**Docker backend blocked:** {_md_cell(docker.get('blocker'))}"
        )
    return "\n\n".join(lines)


def _user_simulator_block(data: dict | None) -> str:
    lines = ["### User simulator"]
    if not isinstance(data, dict):
        lines.append(
            _missing_note(
                RESULTS_FILES["user_simulator"],
                "user_simulator",
                "User simulator",
            )
        )
        return "\n\n".join(lines)
    verdict = _verdict_line(data)
    if verdict:
        lines.append(f"**Verdict:** {verdict}")
    summary = _dict(data.get("summary"))
    if summary:
        lines.append(
            _metric_table(
                [
                    (
                        "Policies evaluated",
                        _fmt_int(summary.get("policies_evaluated")),
                    ),
                    (
                        "Policies succeeded",
                        _fmt_int(summary.get("policies_succeeded")),
                    ),
                    ("Task success rate", _fmt_pct(summary.get("task_success_rate"))),
                    (
                        "Mean turns to completion",
                        _fmt_num(summary.get("mean_turns_to_completion"), 2),
                    ),
                    (
                        "Mean turns to success",
                        _fmt_num(summary.get("mean_turns_to_success"), 2),
                    ),
                    ("Total turns", _fmt_int(summary.get("total_turns"))),
                    (
                        "Total constraint violations",
                        _fmt_int(summary.get("total_constraint_violations")),
                    ),
                    (
                        "Total violating turns",
                        _fmt_int(summary.get("total_violating_turns")),
                    ),
                    (
                        "Mean constraint violation rate",
                        _fmt_pct(summary.get("mean_constraint_violation_rate")),
                    ),
                    (
                        "Corrections issued",
                        _fmt_int(summary.get("corrections_issued")),
                    ),
                    (
                        "Corrections recovered",
                        _fmt_int(summary.get("corrections_recovered")),
                    ),
                    (
                        "Overall recovery rate",
                        _fmt_pct(summary.get("overall_recovery_rate")),
                    ),
                    (
                        "Drifting recovery rate",
                        _fmt_pct(summary.get("drifting_recovery_rate")),
                    ),
                    (
                        "Stubborn recovery rate",
                        _fmt_pct(summary.get("stubborn_recovery_rate")),
                    ),
                    (
                        "Emoji-drifter recovery rate",
                        _fmt_pct(summary.get("emoji_drifter_recovery_rate")),
                    ),
                    (
                        "Drifting violations",
                        _fmt_int(summary.get("drifting_violations")),
                    ),
                    (
                        "Stubborn violations",
                        _fmt_int(summary.get("stubborn_violations")),
                    ),
                    (
                        "Partial components missing",
                        _fmt_list(summary.get("partial_components_missing")),
                    ),
                    ("Drift detected", _fmt_bool(summary.get("drift_detected"))),
                    (
                        "Recovery detected",
                        _fmt_bool(summary.get("recovery_detected")),
                    ),
                ]
            )
        )
    persona = _dict(data.get("persona"))
    goal = _dict(data.get("goal"))
    if persona or goal:
        lines.append("#### Persona and goal")
        lines.append(
            _metric_table(
                [
                    ("Name", _md_cell(persona.get("name"))),
                    ("Role", _md_cell(persona.get("role"))),
                    ("Background", _md_cell(persona.get("background"))),
                    ("Constraints", _fmt_list(persona.get("constraints"))),
                    ("Max words", _fmt_int(persona.get("max_words"))),
                    ("Forbidden terms", _fmt_list(persona.get("forbidden_terms"))),
                    ("No emoji", _fmt_bool(persona.get("no_emoji"))),
                    ("Budget cap (GBP)", _fmt_num(persona.get("budget_cap_gbp"), 2)),
                    ("Goal", _md_cell(goal.get("description"))),
                    ("Goal components", _fmt_list(goal.get("components"))),
                ]
            )
        )
    policies = _dict(data.get("policies"))
    if policies:
        lines.append("#### Policies")
        rows = []
        for name, policy in policies.items():
            policy = _dict(policy)
            rows.append(
                [
                    _md_cell(policy.get("policy") or name),
                    _fmt_bool(policy.get("task_success")),
                    _fmt_bool(policy.get("goal_complete")),
                    _fmt_int(policy.get("total_turns")),
                    _fmt_int(policy.get("turns_to_completion")),
                    _fmt_int(policy.get("constraint_violations_total")),
                    _fmt_int(policy.get("violating_turns")),
                    _fmt_int(policy.get("corrections_issued")),
                    _fmt_int(policy.get("corrections_recovered")),
                    _fmt_num(policy.get("recovery_rate"), 3),
                    _fmt_list(policy.get("components_missing")),
                ]
            )
        lines.append(
            _md_table(
                [
                    "Policy",
                    "Task success",
                    "Goal complete",
                    "Turns",
                    "Turns to completion",
                    "Violations",
                    "Violating turns",
                    "Corrections issued",
                    "Recovered",
                    "Recovery rate",
                    "Components missing",
                ],
                rows,
                right={3, 4, 5, 6, 7, 8, 9},
            )
        )
    if _first(summary.get("blocked"), data.get("blocked")):
        blocker = _first(data.get("blocker"), summary.get("blocker"))
        note = "**Blocked:** user simulator reported blocked=true"
        if blocker:
            note += f" — {_md_cell(blocker)}"
        lines.append(note + ".")
    return "\n\n".join(lines)


def _multimodal_block(data: dict | None) -> str:
    lines = ["### Multimodal eval"]
    if not isinstance(data, dict):
        lines.append(
            _missing_note(
                RESULTS_FILES["multimodal"], "multimodal_eval", "Multimodal eval"
            )
        )
        return "\n\n".join(lines)
    verdict = _verdict_line(data)
    if verdict:
        lines.append(f"**Verdict:** {verdict}")
    summary = _dict(data.get("summary"))
    if summary:
        lines.append(
            _metric_table(
                [
                    (
                        "OCR MLP clean accuracy",
                        _fmt_pct(summary.get("ocr_mlp_clean_accuracy")),
                    ),
                    (
                        "OCR MLP noisy accuracy",
                        _fmt_pct(summary.get("ocr_mlp_noisy_accuracy")),
                    ),
                    (
                        "OCR centroid clean accuracy",
                        _fmt_pct(summary.get("ocr_centroid_clean_accuracy")),
                    ),
                    (
                        "OCR centroid noisy accuracy",
                        _fmt_pct(summary.get("ocr_centroid_noisy_accuracy")),
                    ),
                    ("OCR train digits", _fmt_int(summary.get("ocr_num_train"))),
                    ("OCR test digits", _fmt_int(summary.get("ocr_num_test"))),
                    ("OCR params", _fmt_int(summary.get("ocr_params"))),
                    ("UI IoU hit rate", _fmt_pct(summary.get("ui_iou_hit_rate"))),
                    (
                        "UI text query accuracy",
                        _fmt_pct(summary.get("ui_text_query_accuracy")),
                    ),
                    (
                        "UI description query accuracy",
                        _fmt_pct(summary.get("ui_description_query_accuracy")),
                    ),
                    (
                        "UI center hit rate",
                        _fmt_pct(summary.get("ui_center_hit_rate")),
                    ),
                    (
                        "UI label resolution accuracy",
                        _fmt_pct(summary.get("ui_label_resolution_accuracy")),
                    ),
                    ("UI mean IoU", _fmt_num(summary.get("ui_mean_iou"), 4)),
                    (
                        "UI mean center distance (px)",
                        _fmt_num(summary.get("ui_mean_center_distance_px"), 2),
                    ),
                    ("UI queries", _fmt_int(summary.get("ui_num_queries"))),
                    ("UI screens", _fmt_int(summary.get("ui_num_screens"))),
                    (
                        "UI center-prior center hit rate",
                        _fmt_pct(summary.get("ui_center_prior_center_hit_rate")),
                    ),
                    ("Audio status", _md_cell(summary.get("audio_status"))),
                    ("Audio blocked", _fmt_bool(summary.get("audio_blocked"))),
                    ("Audio blocker", _md_cell(summary.get("audio_blocker"))),
                    (
                        "Audio utterances",
                        _fmt_int(summary.get("audio_num_utterances")),
                    ),
                    (
                        "ASR mean latency (s)",
                        _fmt_num(summary.get("asr_mean_latency_s"), 3),
                    ),
                    ("ASR mean RTF", _fmt_num(summary.get("asr_mean_rtf"), 3)),
                    ("Audio mean WER", _fmt_num(summary.get("audio_mean_wer"), 4)),
                    (
                        "Turn-taking mean response start (s)",
                        _fmt_num(summary.get("turn_taking_mean_response_start_s"), 3),
                    ),
                    (
                        "Turn-taking mean latency (s)",
                        _fmt_num(summary.get("turn_taking_mean_latency_s"), 3),
                    ),
                    (
                        "Turn-taking success rate",
                        _fmt_pct(summary.get("turn_taking_success_rate")),
                    ),
                    (
                        "Turn-taking success rate @5s",
                        _fmt_pct(summary.get("turn_taking_success_rate_at_5s")),
                    ),
                ]
            )
        )
    ocr = _dict(data.get("ocr"))
    if ocr:
        lines.append("#### OCR")
        mlp = _dict(ocr.get("mlp"))
        centroid = _dict(ocr.get("centroid"))
        lines.append(
            _md_table(
                ["Model", "Clean accuracy", "Noisy accuracy"],
                [
                    [
                        "MLP",
                        _fmt_pct(mlp.get("clean_accuracy")),
                        _fmt_pct(mlp.get("noisy_accuracy")),
                    ],
                    [
                        "Centroid",
                        _fmt_pct(centroid.get("clean_accuracy")),
                        _fmt_pct(centroid.get("noisy_accuracy")),
                    ],
                ],
                right={1, 2},
            )
        )
        lines.append(
            _metric_table(
                [
                    ("Train digits", _fmt_int(ocr.get("num_train"))),
                    ("Test digits", _fmt_int(ocr.get("num_test"))),
                    ("Image size", _fmt_int(ocr.get("image_size"))),
                    ("Noise level", _fmt_num(ocr.get("noise_level"), 2)),
                    ("Chance accuracy", _fmt_pct(ocr.get("chance_accuracy"))),
                    (
                        "MLP params",
                        _fmt_int(_dict(ocr.get("model")).get("params")),
                    ),
                    (
                        "MLP final loss",
                        _fmt_num(_dict(ocr.get("train")).get("final_loss"), 6),
                    ),
                ]
            )
        )
    ui = _dict(data.get("ui_grounding"))
    if ui:
        lines.append("#### UI grounding")
        rows = []
        overall = _dict(ui.get("overall"))
        if overall:
            rows.append(
                [
                    "overall",
                    _fmt_int(overall.get("n")),
                    _fmt_pct(overall.get("iou_hit_rate")),
                    _fmt_pct(overall.get("center_hit_rate")),
                    _fmt_pct(overall.get("label_resolution_accuracy")),
                    _fmt_num(overall.get("mean_iou"), 4),
                    _fmt_num(overall.get("mean_center_distance_px"), 2),
                ]
            )
        for label, key in (("query type", "by_query_type"), ("kind", "by_kind")):
            mapping = _dict(ui.get(key))
            for name, row in mapping.items():
                row = _dict(row)
                rows.append(
                    [
                        f"{label}: {name}",
                        _fmt_int(row.get("n")),
                        _fmt_pct(row.get("iou_hit_rate")),
                        _fmt_pct(row.get("center_hit_rate")),
                        _fmt_pct(row.get("label_resolution_accuracy")),
                        _fmt_num(row.get("mean_iou"), 4),
                        _fmt_num(row.get("mean_center_distance_px"), 2),
                    ]
                )
        lines.append(
            _md_table(
                [
                    "Slice",
                    "n",
                    "IoU hit rate",
                    "Center hit rate",
                    "Label resolution",
                    "Mean IoU",
                    "Mean center distance (px)",
                ],
                rows,
                right={1, 2, 3, 4, 5, 6},
            )
        )
        center_prior = _dict(ui.get("center_prior"))
        if center_prior:
            lines.append(
                _metric_table(
                    [
                        (
                            "Center-prior center hit rate",
                            _fmt_pct(center_prior.get("center_hit_rate")),
                        ),
                        (
                            "Center-prior IoU hit rate",
                            _fmt_pct(center_prior.get("iou_hit_rate")),
                        ),
                    ]
                )
            )
    audio = _dict(data.get("audio"))
    if audio:
        lines.append("#### Audio")
        lines.append(
            _metric_table(
                [
                    ("Status", _md_cell(audio.get("status"))),
                    ("Blocked", _fmt_bool(audio.get("blocked"))),
                    ("Blocker", _md_cell(audio.get("blocker"))),
                    ("Utterances", _fmt_int(audio.get("num_utterances"))),
                    ("TTS backend", _md_cell(audio.get("tts_backend"))),
                    ("Whisper model", _md_cell(audio.get("model_size"))),
                    ("Device", _md_cell(audio.get("device"))),
                    ("Compute type", _md_cell(audio.get("compute_type"))),
                    ("Model load (s)", _fmt_num(audio.get("model_load_s"), 3)),
                    (
                        "ASR mean latency (s)",
                        _fmt_num(audio.get("asr_mean_latency_s"), 3),
                    ),
                    (
                        "ASR median latency (s)",
                        _fmt_num(audio.get("asr_median_latency_s"), 3),
                    ),
                    (
                        "ASR p95 latency (s)",
                        _fmt_num(audio.get("asr_p95_latency_s"), 3),
                    ),
                    ("ASR mean RTF", _fmt_num(audio.get("asr_mean_rtf"), 3)),
                    ("Mean WER", _fmt_num(audio.get("mean_wer"), 4)),
                    (
                        "Exact match rate",
                        _fmt_pct(audio.get("exact_match_rate")),
                    ),
                    (
                        "Mean response start (s)",
                        _fmt_num(audio.get("mean_response_start_s"), 3),
                    ),
                    (
                        "Mean turn latency (s)",
                        _fmt_num(audio.get("mean_turn_latency_s"), 3),
                    ),
                    (
                        "Turn-taking success rate",
                        _fmt_pct(audio.get("turn_taking_success_rate")),
                    ),
                    (
                        "Turn-taking success rate @5s",
                        _fmt_pct(audio.get("turn_taking_success_rate_at_5s")),
                    ),
                ]
            )
        )
    if _first(summary.get("audio_blocked"), _dict(data.get("audio")).get("blocked")):
        blocker = _first(
            _dict(data.get("audio")).get("blocker"), summary.get("audio_blocker")
        )
        note = "**Blocked:** audio evaluation reported blocked=true"
        if blocker:
            note += f" — {_md_cell(blocker)}"
        lines.append(note + ".")
    return "\n\n".join(lines)


def _long_context_block(data: dict | None) -> str:
    lines = ["### Long-context v2"]
    if not isinstance(data, dict):
        lines.append(
            _missing_note(
                RESULTS_FILES["long_context"], "long_context_v2", "Long-context v2"
            )
        )
        return "\n\n".join(lines)
    verdict = _verdict_line(data)
    if verdict:
        lines.append(f"**Verdict:** {verdict}")
    summary = _dict(data.get("summary"))
    model = _dict(data.get("model"))
    training = _dict(data.get("training"))
    if summary:
        lines.append(
            _metric_table(
                [
                    (
                        "Model 2-hop mean accuracy",
                        _fmt_num(summary.get("model_2hop_mean_accuracy"), 3),
                    ),
                    (
                        "Model 3-hop mean accuracy",
                        _fmt_num(summary.get("model_3hop_mean_accuracy"), 3),
                    ),
                    (
                        "Model overall mean accuracy",
                        _fmt_num(summary.get("model_overall_mean_accuracy"), 3),
                    ),
                    (
                        "Pattern 2-hop mean accuracy",
                        _fmt_num(summary.get("pattern_2hop_mean_accuracy"), 3),
                    ),
                    (
                        "Pattern 3-hop mean accuracy",
                        _fmt_num(summary.get("pattern_3hop_mean_accuracy"), 3),
                    ),
                    ("Chance accuracy", _fmt_pct(summary.get("chance_accuracy"))),
                    ("Training steps", _fmt_int(summary.get("steps"))),
                    ("Eval examples", _fmt_int(summary.get("eval_examples"))),
                    (
                        "Context lengths",
                        _fmt_list(summary.get("context_lengths")),
                    ),
                    ("LITM lengths", _fmt_list(summary.get("litm_lengths"))),
                    (
                        "Context-rot first length",
                        _fmt_int(summary.get("context_rot_first_length")),
                    ),
                    (
                        "Context-rot last length",
                        _fmt_int(summary.get("context_rot_last_length")),
                    ),
                    (
                        "Context-rot first accuracy",
                        _fmt_num(summary.get("context_rot_first_accuracy"), 3),
                    ),
                    (
                        "Context-rot last accuracy",
                        _fmt_num(summary.get("context_rot_last_accuracy"), 3),
                    ),
                    (
                        "Context-rot drop",
                        _fmt_signed(summary.get("context_rot_drop"), 3),
                    ),
                    (
                        "LITM middle-minus-edges @128",
                        _fmt_signed(
                            summary.get("lost_in_middle_128_middle_minus_edges"), 3
                        ),
                    ),
                    (
                        "LITM middle-minus-edges @256",
                        _fmt_signed(
                            summary.get("lost_in_middle_256_middle_minus_edges"), 3
                        ),
                    ),
                    (
                        "LITM middle-minus-edges @512",
                        _fmt_signed(
                            summary.get("lost_in_middle_512_middle_minus_edges"), 3
                        ),
                    ),
                    ("Model params", _fmt_int(model.get("params"))),
                    (
                        "Model layers / dim",
                        f"{_fmt_int(_dict(model.get('config')).get('n_layer'))} / "
                        f"{_fmt_int(_dict(model.get('config')).get('n_embd'))}",
                    ),
                    (
                        "Training elapsed (s)",
                        _fmt_num(training.get("elapsed_s"), 2),
                    ),
                ]
            )
        )
    context_rot = _dict(data.get("context_rot"))
    by_length = _dict(context_rot.get("by_length"))
    if by_length:
        lines.append("#### Context rot by length")
        rows = []
        for length, entry in by_length.items():
            entry = _dict(entry)
            two = _dict(entry.get("2hop"))
            three = _dict(entry.get("3hop"))
            rows.append(
                [
                    _fmt_int(length),
                    _fmt_num(two.get("mean_accuracy"), 3),
                    _fmt_num(three.get("mean_accuracy"), 3),
                    _fmt_num(entry.get("overall_mean_accuracy"), 3),
                ]
            )
        lines.append(
            _md_table(
                ["Length", "2-hop", "3-hop", "Overall"],
                rows,
                right={0, 1, 2, 3},
            )
        )
    litm = _dict(data.get("lost_in_the_middle"))
    litm_by_length = _dict(litm.get("by_length"))
    if litm_by_length:
        lines.append("#### Lost in the middle")
        rows = []
        for length, entry in litm_by_length.items():
            entry = _dict(entry)
            two = _dict(entry.get("2hop"))
            three = _dict(entry.get("3hop"))
            overall = _dict(entry.get("overall"))
            rows.append(
                [
                    _fmt_int(length),
                    _fmt_num(two.get("mean_accuracy"), 3),
                    _fmt_num(three.get("mean_accuracy"), 3),
                    _fmt_num(overall.get("mean_accuracy"), 3),
                    _fmt_num(overall.get("middle_accuracy"), 3),
                    _fmt_num(overall.get("edge_accuracy"), 3),
                    _fmt_signed(overall.get("middle_minus_edges"), 3),
                ]
            )
        lines.append(
            _md_table(
                [
                    "Length",
                    "2-hop",
                    "3-hop",
                    "Overall",
                    "Middle",
                    "Edges",
                    "Middle minus edges",
                ],
                rows,
                right={0, 1, 2, 3, 4, 5, 6},
            )
        )
    pattern = _dict(data.get("pattern_baseline"))
    pattern_by_length = _dict(pattern.get("by_length"))
    if pattern_by_length:
        lines.append("#### Pattern baseline")
        rows = []
        for length, entry in pattern_by_length.items():
            entry = _dict(entry)
            two = _dict(entry.get("2hop"))
            three = _dict(entry.get("3hop"))
            rows.append(
                [
                    _fmt_int(length),
                    _fmt_int(two.get("n")),
                    _fmt_num(two.get("accuracy"), 3),
                    _fmt_int(three.get("n")),
                    _fmt_num(three.get("accuracy"), 3),
                ]
            )
        lines.append(
            _md_table(
                ["Length", "2-hop n", "2-hop accuracy", "3-hop n", "3-hop accuracy"],
                rows,
                right={0, 1, 2, 3, 4},
            )
        )
    if _first(summary.get("blocked"), data.get("blocked")):
        blocker = _first(data.get("blocker"), summary.get("blocker"))
        note = "**Blocked:** long-context v2 reported blocked=true"
        if blocker:
            note += f" — {_md_cell(blocker)}"
        lines.append(note + ".")
    return "\n\n".join(lines)


def _memory_eval_block(data: dict | None) -> str:
    lines = ["### Memory eval"]
    if not isinstance(data, dict):
        lines.append(
            _missing_note(RESULTS_FILES["memory_eval"], "memory_eval", "Memory eval")
        )
        return "\n\n".join(lines)
    verdict = _verdict_line(data)
    if verdict:
        lines.append(f"**Verdict:** {verdict}")
    summary = _dict(data.get("summary"))
    if summary:
        lines.append(
            _metric_table(
                [
                    ("Target facts", _fmt_int(summary.get("num_target_facts"))),
                    ("Distractors", _fmt_int(summary.get("num_distractors"))),
                    ("Queries", _fmt_int(summary.get("num_queries"))),
                    ("k", _fmt_int(summary.get("k"))),
                    (
                        "Embedder backend",
                        _md_cell(summary.get("embedder_backend")),
                    ),
                    ("Persistence ok", _fmt_bool(summary.get("persistence_ok"))),
                    (
                        "Persistence reloads",
                        _fmt_int(summary.get("persistence_reloads")),
                    ),
                    (
                        "Keyword precision@k",
                        _fmt_num(summary.get("keyword_precision_at_k"), 3),
                    ),
                    (
                        "Keyword recall@k",
                        _fmt_num(summary.get("keyword_recall_at_k"), 3),
                    ),
                    ("Keyword MRR", _fmt_num(summary.get("keyword_mrr"), 3)),
                    (
                        "Keyword hit rate@k",
                        _fmt_num(summary.get("keyword_hit_rate_at_k"), 3),
                    ),
                    (
                        "Semantic precision@k",
                        _fmt_num(summary.get("semantic_precision_at_k"), 3),
                    ),
                    (
                        "Semantic recall@k",
                        _fmt_num(summary.get("semantic_recall_at_k"), 3),
                    ),
                    ("Semantic MRR", _fmt_num(summary.get("semantic_mrr"), 3)),
                    (
                        "Semantic hit rate@k",
                        _fmt_num(summary.get("semantic_hit_rate_at_k"), 3),
                    ),
                    (
                        "Hybrid precision@k",
                        _fmt_num(summary.get("hybrid_precision_at_k"), 3),
                    ),
                    (
                        "Hybrid recall@k",
                        _fmt_num(summary.get("hybrid_recall_at_k"), 3),
                    ),
                    ("Hybrid MRR", _fmt_num(summary.get("hybrid_mrr"), 3)),
                    (
                        "Hybrid hit rate@k",
                        _fmt_num(summary.get("hybrid_hit_rate_at_k"), 3),
                    ),
                    (
                        "Semantic-decay recall@k",
                        _fmt_num(summary.get("semantic_decay_recall_at_k"), 3),
                    ),
                    (
                        "Semantic-decay MRR",
                        _fmt_num(summary.get("semantic_decay_mrr"), 3),
                    ),
                    (
                        "Forgetting headline decay rate",
                        _fmt_num(summary.get("forgetting_headline_decay_rate"), 2),
                    ),
                    (
                        "Forgetting initial recall",
                        _fmt_num(summary.get("forgetting_initial_recall"), 3),
                    ),
                    (
                        "Forgetting final recall",
                        _fmt_num(summary.get("forgetting_final_recall"), 3),
                    ),
                    (
                        "Forgetting half-life (sessions)",
                        _fmt_num(summary.get("forgetting_half_life_sessions"), 2),
                    ),
                    (
                        "No-decay final recall",
                        _fmt_num(summary.get("forgetting_no_decay_final_recall"), 3),
                    ),
                ]
            )
        )
    cross_session = _dict(data.get("cross_session"))
    methods = _dict(cross_session.get("methods"))
    if methods:
        lines.append("#### Cross-session retrieval")
        rows = []
        for name, entry in methods.items():
            entry = _dict(entry)
            rows.append(
                [
                    _md_cell(entry.get("method") or name),
                    _fmt_int(entry.get("k")),
                    _fmt_num(entry.get("precision_at_k"), 3),
                    _fmt_num(entry.get("recall_at_k"), 3),
                    _fmt_num(entry.get("mrr"), 3),
                    _fmt_num(entry.get("hit_rate_at_k"), 3),
                    _fmt_num(entry.get("hit_rate_at_1"), 3),
                ]
            )
        lines.append(
            _md_table(
                [
                    "Method",
                    "k",
                    "Precision@k",
                    "Recall@k",
                    "MRR",
                    "Hit rate@k",
                    "Hit rate@1",
                ],
                rows,
                right={1, 2, 3, 4, 5, 6},
            )
        )
        lines.append(
            _metric_table(
                [
                    (
                        "Persistence checks",
                        _fmt_int(
                            len(_list(cross_session.get("persistence_checks")))
                        ),
                    ),
                    (
                        "Persistence ok",
                        _fmt_bool(cross_session.get("persistence_ok")),
                    ),
                    (
                        "Query session",
                        _fmt_int(cross_session.get("query_session")),
                    ),
                ]
            )
        )
    forgetting = _dict(data.get("forgetting_curve"))
    by_decay = _dict(forgetting.get("by_decay_rate"))
    if by_decay:
        lines.append("#### Forgetting curve")
        rows = []
        for rate, entry in by_decay.items():
            entry = _dict(entry)
            rows.append(
                [
                    _fmt_num(entry.get("decay_rate"), 2),
                    _fmt_num(entry.get("initial_recall_at_k"), 3),
                    _fmt_num(entry.get("final_recall_at_k"), 3),
                    _fmt_num(entry.get("retention_ratio"), 3),
                    _fmt_num(entry.get("half_life_sessions"), 2),
                ]
            )
        lines.append(
            _md_table(
                [
                    "Decay rate",
                    "Initial recall",
                    "Final recall",
                    "Retention ratio",
                    "Half-life (sessions)",
                ],
                rows,
                right={0, 1, 2, 3, 4},
            )
        )
        lines.append(
            f"_Delays: {_fmt_list(forgetting.get('delays'))}; "
            f"k={_fmt_int(forgetting.get('k'))}; "
            f"facts={_fmt_int(forgetting.get('num_facts'))}; "
            f"queries={_fmt_int(forgetting.get('num_queries'))}._"
        )
    if _first(summary.get("blocked"), data.get("blocked")):
        blocker = _first(data.get("blocker"), summary.get("blocker"))
        note = "**Blocked:** memory eval reported blocked=true"
        if blocker:
            note += f" — {_md_cell(blocker)}"
        lines.append(note + ".")
    return "\n\n".join(lines)


def _harness_block(data: dict | None) -> str:
    lines = ["### Eval harness"]
    if not isinstance(data, dict):
        lines.append(
            _missing_note(RESULTS_FILES["harness"], "eval_harness", "Eval harness")
        )
        return "\n\n".join(lines)
    verdict = _verdict_line(data)
    if verdict:
        lines.append(f"**Verdict:** {verdict}")
    summary = _dict(data.get("summary"))
    if summary:
        lines.append(
            _metric_table(
                [
                    ("Tier", _md_cell(summary.get("tier"))),
                    (
                        "Suites requested",
                        _fmt_list(summary.get("suites_requested")),
                    ),
                    ("Suites ok", _fmt_int(summary.get("suites_ok"))),
                    ("Suites skipped", _fmt_int(summary.get("suites_skipped"))),
                    ("Suites error", _fmt_int(summary.get("suites_error"))),
                    (
                        "Parallel speedup",
                        _fmt_ratio(summary.get("parallel_speedup")),
                    ),
                    (
                        "Parallel efficiency",
                        _fmt_num(summary.get("parallel_efficiency"), 3),
                    ),
                    (
                        "Parallel results match",
                        _fmt_bool(summary.get("parallel_results_match")),
                    ),
                    ("Cache speedup", _fmt_ratio(summary.get("cache_speedup"))),
                    (
                        "Warm cache hit rate",
                        _fmt_pct(summary.get("warm_cache_hit_rate")),
                    ),
                    (
                        "Real judge available",
                        _fmt_bool(summary.get("real_judge_available")),
                    ),
                    (
                        "Real judge speedup",
                        _fmt_ratio(summary.get("real_judge_speedup")),
                    ),
                    (
                        "Real judge cache speedup",
                        _fmt_ratio(summary.get("real_judge_cache_speedup")),
                    ),
                    (
                        "Fast tier items",
                        _fmt_int(summary.get("fast_tier_items")),
                    ),
                    (
                        "Fast tier latency (ms)",
                        _fmt_num(summary.get("fast_tier_latency_ms"), 2),
                    ),
                    (
                        "Fast tier coverage",
                        _fmt_pct(summary.get("fast_tier_coverage")),
                    ),
                    (
                        "Fast tier mean score",
                        _fmt_num(summary.get("fast_tier_mean_score"), 3),
                    ),
                    (
                        "Full tier items",
                        _fmt_int(summary.get("full_tier_items")),
                    ),
                    (
                        "Full tier latency (ms)",
                        _fmt_num(summary.get("full_tier_latency_ms"), 2),
                    ),
                    (
                        "Full tier coverage",
                        _fmt_pct(summary.get("full_tier_coverage")),
                    ),
                    (
                        "Full tier mean score",
                        _fmt_num(summary.get("full_tier_mean_score"), 3),
                    ),
                    (
                        "Tier agreement Pearson",
                        _fmt_num(summary.get("tier_agreement_pearson"), 3),
                    ),
                    (
                        "Tier agreement within one",
                        _fmt_pct(summary.get("tier_agreement_within_one")),
                    ),
                    (
                        "Judge backend",
                        _md_cell(summary.get("judge_backend")),
                    ),
                    ("Judge model", _md_cell(summary.get("judge_model"))),
                    ("Judge n items", _fmt_int(summary.get("judge_n_items"))),
                    (
                        "Judge mean score",
                        _fmt_num(summary.get("judge_mean_score"), 3),
                    ),
                    (
                        "Judge cache hit rate",
                        _fmt_pct(summary.get("judge_cache_hit_rate")),
                    ),
                    (
                        "Golden passed / total",
                        f"{_fmt_int(summary.get('golden_passed'))}/"
                        f"{_fmt_int(summary.get('golden_total'))}",
                    ),
                    (
                        "Golden pass rate",
                        _fmt_pct(summary.get("golden_pass_rate")),
                    ),
                    (
                        "Golden regressions",
                        _fmt_int(len(_list(summary.get("golden_regressions")))),
                    ),
                    (
                        "Golden v2 passed / total",
                        f"{_fmt_int(summary.get('golden_v2_passed'))}/"
                        f"{_fmt_int(summary.get('golden_v2_total'))}",
                    ),
                    (
                        "Golden v2 pass rate",
                        _fmt_pct(summary.get("golden_v2_pass_rate")),
                    ),
                    (
                        "Golden v2 gate passed",
                        _fmt_bool(summary.get("golden_v2_gate_passed")),
                    ),
                    (
                        "Golden v2 dataset hash",
                        _fmt_hash(summary.get("golden_v2_dataset_hash")),
                    ),
                    (
                        "Agents MCP roundtrip ok",
                        _fmt_bool(summary.get("agents_mcp_roundtrip_ok")),
                    ),
                    (
                        "Agents memory recall hit rate",
                        _fmt_pct(summary.get("agents_memory_recall_hit_rate")),
                    ),
                    (
                        "Agents multi-agent completed",
                        _fmt_bool(summary.get("agents_multi_agent_completed")),
                    ),
                    (
                        "Agent evals coding pass@1",
                        _fmt_num(summary.get("agent_evals_coding_pass_at_1"), 3),
                    ),
                    (
                        "Agent evals retry pass@1",
                        _fmt_num(summary.get("agent_evals_retry_pass_at_1"), 3),
                    ),
                    (
                        "Agent evals no-retry pass@1",
                        _fmt_num(summary.get("agent_evals_no_retry_pass_at_1"), 3),
                    ),
                    (
                        "Agent evals guarded pass rate",
                        _fmt_pct(summary.get("agent_evals_guarded_pass_rate")),
                    ),
                    (
                        "Agent evals unguarded pass rate",
                        _fmt_pct(summary.get("agent_evals_unguarded_pass_rate")),
                    ),
                    (
                        "Coding agent success rate",
                        _fmt_pct(summary.get("coding_agent_success_rate")),
                    ),
                    (
                        "Coding agent tasks solved",
                        _fmt_int(summary.get("coding_agent_tasks_solved")),
                    ),
                    (
                        "Dataset version",
                        _md_cell(summary.get("dataset_version")),
                    ),
                    (
                        "Dataset version source",
                        _md_cell(summary.get("dataset_version_source")),
                    ),
                    (
                        "Blocked sections",
                        _fmt_list(summary.get("blocked_sections")),
                    ),
                    (
                        "Total elapsed (s)",
                        _fmt_num(summary.get("total_elapsed_s"), 2),
                    ),
                ]
            )
        )
    suites = _dict(data.get("suites"))
    if suites:
        lines.append("#### Unified runner suites")
        rows = []
        for name, entry in suites.items():
            entry = _dict(entry)
            suite_summary = _dict(entry.get("summary"))
            if name == "golden":
                key_result = (
                    f"{_fmt_int(suite_summary.get('passed'))}/"
                    f"{_fmt_int(suite_summary.get('total'))} passed"
                )
            elif name == "golden_v2":
                key_result = (
                    f"{_fmt_int(suite_summary.get('passed'))}/"
                    f"{_fmt_int(suite_summary.get('total'))} passed "
                    f"({_md_cell(suite_summary.get('mode'))})"
                )
            elif name == "judge":
                key_result = (
                    f"{_fmt_int(suite_summary.get('n_items'))} items, mean "
                    f"{_fmt_num(suite_summary.get('mean_score'), 3)}"
                )
            elif name == "agents":
                key_result = (
                    f"MCP ok={_fmt_bool(suite_summary.get('mcp_roundtrip_ok'))}, "
                    f"memory recall="
                    f"{_fmt_pct(suite_summary.get('memory_recall_hit_rate'))}, "
                    f"multi-agent completed="
                    f"{_fmt_bool(suite_summary.get('multi_agent_completed'))}"
                )
            elif name == "agent_evals":
                key_result = (
                    f"coding pass@1="
                    f"{_fmt_num(suite_summary.get('coding_pass_at_1'), 2)}, "
                    f"retry="
                    f"{_fmt_num(suite_summary.get('agent_retry_pass_at_1'), 2)} vs "
                    f"no-retry="
                    f"{_fmt_num(suite_summary.get('agent_no_retry_pass_at_1'), 2)}"
                )
            elif name == "coding_agent":
                key_result = (
                    f"{_fmt_int(suite_summary.get('tasks_solved'))}/"
                    f"{_fmt_int(suite_summary.get('tasks_total'))} tasks solved"
                )
            else:
                key_result = _md_cell(suite_summary)
            rows.append(
                [
                    name,
                    _md_cell(entry.get("status")),
                    _fmt_num(entry.get("elapsed_s"), 3),
                    key_result,
                ]
            )
        lines.append(
            _md_table(
                ["Suite", "Status", "Elapsed (s)", "Key result"],
                rows,
                right={2},
            )
        )
    parallel = _dict(data.get("parallel_benchmark"))
    real_judge = _dict(data.get("real_judge_benchmark"))
    if parallel or real_judge:
        lines.append("#### Parallel judge calls and caching")
        rows = []
        for label, entry in (
            ("Simulated judge", parallel),
            ("Real local judge", real_judge),
        ):
            if not entry:
                continue
            rows.append(
                [
                    label,
                    _md_cell(entry.get("judge_backend")),
                    _md_cell(entry.get("judge_model")),
                    _fmt_int(entry.get("n_items")),
                    _fmt_int(entry.get("max_workers")),
                    _fmt_int(entry.get("repeats")),
                    _fmt_num(entry.get("sequential_s"), 4),
                    _fmt_num(entry.get("parallel_s"), 4),
                    _fmt_num(entry.get("warm_cache_s"), 6),
                    _fmt_ratio(entry.get("speedup")),
                    _fmt_ratio(entry.get("cache_speedup")),
                    _fmt_num(entry.get("parallel_efficiency"), 3),
                    _fmt_bool(entry.get("results_match")),
                    _fmt_num(entry.get("parallel_latency_per_item_ms"), 3),
                ]
            )
        lines.append(
            _md_table(
                [
                    "Benchmark",
                    "Backend",
                    "Judge",
                    "n items",
                    "Workers",
                    "Repeats",
                    "Sequential (s)",
                    "Parallel (s)",
                    "Warm cache (s)",
                    "Speedup",
                    "Cache speedup",
                    "Efficiency",
                    "Results match",
                    "Parallel latency/item (ms)",
                ],
                rows,
                right={3, 4, 5, 6, 7, 8, 9, 10, 11, 13},
            )
        )
    tier_tradeoff = _dict(data.get("tier_tradeoff"))
    tiers = _dict(tier_tradeoff.get("tiers"))
    if tiers:
        lines.append("#### Fast vs full tiers")
        rows = []
        for name, entry in tiers.items():
            entry = _dict(entry)
            tier_summary = _dict(entry.get("summary"))
            rows.append(
                [
                    _md_cell(tier_summary.get("tier") or name),
                    _md_cell(tier_summary.get("judge_backend")),
                    _md_cell(tier_summary.get("judge_model")),
                    _fmt_int(tier_summary.get("n_items")),
                    _fmt_int(tier_summary.get("total_items")),
                    _fmt_pct(tier_summary.get("coverage")),
                    _fmt_num(tier_summary.get("elapsed_s"), 4),
                    _fmt_num(tier_summary.get("latency_per_item_ms"), 3),
                    _fmt_num(tier_summary.get("throughput_items_per_s"), 3),
                    _fmt_num(tier_summary.get("mean_score"), 3),
                    _fmt_num(tier_summary.get("std"), 3),
                    _fmt_num(tier_summary.get("min_score"), 3),
                    _fmt_num(tier_summary.get("max_score"), 3),
                    _fmt_int(tier_summary.get("n_errors")),
                    _fmt_int(tier_summary.get("n_cache_hits")),
                    f"{_fmt_int(tier_summary.get('tokens_in'))} / "
                    f"{_fmt_int(tier_summary.get('tokens_out'))}",
                    _fmt_num(tier_summary.get("api_cost_usd"), 4),
                ]
            )
        lines.append(
            _md_table(
                [
                    "Tier",
                    "Judge backend",
                    "Judge model",
                    "Items",
                    "Total items",
                    "Coverage",
                    "Elapsed (s)",
                    "Latency/item (ms)",
                    "Throughput (items/s)",
                    "Mean score",
                    "Std",
                    "Min",
                    "Max",
                    "Errors",
                    "Cache hits",
                    "Tokens in / out",
                    "API cost (USD)",
                ],
                rows,
                right={3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16},
            )
        )
        overlap = _dict(tier_tradeoff.get("overlap"))
        if overlap:
            agreement = _dict(overlap.get("agreement"))
            lines.append("#### Tier agreement")
            lines.append(
                _metric_table(
                    [
                        ("Overlap items", _fmt_int(overlap.get("n_overlap"))),
                        ("Scored items", _fmt_int(overlap.get("n_scored"))),
                        (
                            "Pearson r",
                            _fmt_num(agreement.get("pearson_r"), 3),
                        ),
                        (
                            "Spearman rho",
                            _fmt_num(agreement.get("spearman_rho"), 3),
                        ),
                        (
                            "Mean abs diff",
                            _fmt_num(agreement.get("mean_abs_diff"), 3),
                        ),
                        (
                            "Within-one rate",
                            _fmt_pct(agreement.get("within_one_rate")),
                        ),
                        (
                            "Mean score fast",
                            _fmt_num(overlap.get("mean_score_fast"), 3),
                        ),
                        (
                            "Mean score full",
                            _fmt_num(overlap.get("mean_score_full"), 3),
                        ),
                        (
                            "Mean score delta",
                            _fmt_signed(overlap.get("mean_score_delta"), 3),
                        ),
                        (
                            "Latency ratio full / fast",
                            _fmt_ratio(overlap.get("latency_ratio_full_over_fast")),
                        ),
                        (
                            "Coverage ratio full / fast",
                            _fmt_ratio(overlap.get("coverage_ratio_full_over_fast")),
                        ),
                    ]
                )
            )
    cache = _dict(data.get("cache"))
    if cache:
        lines.append("#### Cache")
        lines.append(
            _metric_table(
                [
                    ("Directory", _md_cell(cache.get("dir"))),
                    ("Total entries", _fmt_int(cache.get("total_entries"))),
                    (
                        "Files",
                        _fmt_int(len(_list(cache.get("files")))),
                    ),
                ]
            )
        )
        files = _list(cache.get("files"))
        if files:
            rows = []
            for entry in files:
                entry = _dict(entry)
                rows.append(
                    [
                        _md_cell(entry.get("path")),
                        _fmt_int(entry.get("entries")),
                        _fmt_int(entry.get("bytes")),
                    ]
                )
            lines.append(
                _md_table(
                    ["Cache file", "Entries", "Bytes"],
                    rows,
                    right={1, 2},
                )
            )
    if _first(summary.get("blocked"), data.get("blocked")):
        blocker = _first(data.get("blocker"), summary.get("blocker"))
        sections = _list(
            _first(summary.get("blocked_sections"), data.get("blocked_sections"))
        )
        note = "**Blocked:** eval harness reported blocked=true"
        if sections:
            note += f" — blocked sections: {_fmt_list(sections)}"
        if blocker:
            note += f" — {_md_cell(blocker)}"
        lines.append(note + ".")
    elif _list(data.get("blocked_sections")):
        lines.append(
            f"**Blocked sections:** {_fmt_list(data.get('blocked_sections'))}."
        )
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def _judge_section(loaded: dict[str, dict | None], chart_link: str | None) -> str:
    lines = [
        "## Judge loop: judge v2, calibration, bias tests, and pairwise / Elo / Bradley-Terry"
    ]
    if chart_link:
        lines.append(f"![Phase 10 judge and pairwise]({chart_link})")
    lines.append(_judge_v2_block(loaded.get("judge")))
    lines.append(_pairwise_block(loaded.get("pairwise")))
    return "\n\n".join(lines)


def _golden_section(loaded: dict[str, dict | None], chart_link: str | None) -> str:
    lines = [
        "## Golden set v2, dataset versioning, CI gate, and prompt registry"
    ]
    if chart_link:
        lines.append(f"![Phase 10 golden set and dataset]({chart_link})")
    lines.append(_golden_v2_block(loaded.get("golden")))
    lines.append(_dataset_block(loaded.get("dataset")))
    return "\n\n".join(lines)


def _agent_section(loaded: dict[str, dict | None], chart_link: str | None) -> str:
    lines = [
        "## Agent metrics: pass@k / pass^k, trajectory grading, flaky tools, and paired significance tests"
    ]
    if chart_link:
        lines.append(f"![Phase 10 agent evals]({chart_link})")
    lines.append(_agent_evals_block(loaded.get("agent_evals")))
    return "\n\n".join(lines)


def _flywheel_section(loaded: dict[str, dict | None], chart_link: str | None) -> str:
    lines = [
        "## Error-analysis flywheel and implicit production signals"
    ]
    if chart_link:
        lines.append(f"![Phase 10 error-analysis flywheel]({chart_link})")
    lines.append(_error_analysis_block(loaded.get("error_analysis")))
    lines.append(_implicit_signals_block(loaded.get("implicit_signals")))
    return "\n\n".join(lines)


def _safety_section(loaded: dict[str, dict | None], chart_link: str | None) -> str:
    lines = ["## Online evaluation, slice gates, and safety v2"]
    if chart_link:
        lines.append(f"![Phase 10 online, slices, and safety]({chart_link})")
    lines.append(_online_block(loaded.get("online")))
    lines.append(_slices_block(loaded.get("slices")))
    lines.append(_safety_block(loaded.get("safety")))
    return "\n\n".join(lines)


def _evals_section(loaded: dict[str, dict | None], chart_link: str | None) -> str:
    lines = [
        "## Sandbox v2, user simulator, and multimodal / long-context / memory evals"
    ]
    if chart_link:
        lines.append(f"![Phase 10 sandbox, user simulator, and evals]({chart_link})")
    lines.append(_sandbox_block(loaded.get("sandbox")))
    lines.append(_user_simulator_block(loaded.get("user_simulator")))
    lines.append(_multimodal_block(loaded.get("multimodal")))
    lines.append(_long_context_block(loaded.get("long_context")))
    lines.append(_memory_eval_block(loaded.get("memory_eval")))
    return "\n\n".join(lines)


def _harness_section(loaded: dict[str, dict | None], chart_link: str | None) -> str:
    lines = [
        "## Eval harness: parallel judge calls, caching, fast/full tiers, and unified runner"
    ]
    if chart_link:
        lines.append(
            "_See the Phase 10 evals chart above for harness speedups, tier "
            "latency, suite times, and cross-area metrics._"
        )
    lines.append(_harness_block(loaded.get("harness")))
    return "\n\n".join(lines)


def _collect_blockers(loaded: dict[str, dict | None]) -> list[str]:
    bullets: list[str] = []
    for key, label in (
        ("judge", "Judge v2"),
        ("pairwise", "Pairwise / Bradley-Terry / Elo"),
        ("agent_evals", "Agent evals"),
        ("error_analysis", "Error-analysis flywheel"),
        ("implicit_signals", "Implicit production signals"),
        ("safety", "Safety v2"),
        ("user_simulator", "User simulator"),
        ("long_context", "Long-context v2"),
        ("memory_eval", "Memory eval"),
    ):
        data = loaded.get(key)
        if not isinstance(data, dict):
            continue
        summary = _dict(data.get("summary"))
        blocked = _first(data.get("blocked"), summary.get("blocked"))
        if blocked:
            blocker = _first(data.get("blocker"), summary.get("blocker"))
            text = f"**{label}:** reported blocked=true"
            if blocker:
                text += f" — {_md_cell(blocker).rstrip('.')}"
            bullets.append(text + ".")
    golden = loaded.get("golden")
    if isinstance(golden, dict):
        gate = _dict(golden.get("gate"))
        summary = _dict(golden.get("summary"))
        gate_passed = _first(gate.get("passed"), summary.get("gate_passed"))
        if gate_passed is False:
            reasons = _list(gate.get("reasons"))
            bullets.append(
                "**Golden set v2:** CI gate failed"
                + (f" — {_fmt_list(reasons)}" if reasons else "")
                + "."
            )
    slices = loaded.get("slices")
    if isinstance(slices, dict):
        summary = _dict(slices.get("summary"))
        if summary.get("synthetic_gate_passed") is False:
            failed = _fmt_int(summary.get("synthetic_failed_slices"))
            bullets.append(
                f"**Slice gates:** synthetic slice gate failed with {failed} "
                "failed slices (see the Slice gates table)."
            )
        if summary.get("golden_gate_passed") is False:
            failed = _fmt_int(summary.get("golden_failed_slices"))
            bullets.append(
                f"**Slice gates:** golden slice gate failed with {failed} "
                "failed slices."
            )
    online = loaded.get("online")
    if isinstance(online, dict):
        summary = _dict(online.get("summary"))
        real_model = _dict(online.get("real_model"))
        if _first(summary.get("real_model_blocked"), real_model.get("blocked")):
            blocker = _first(
                real_model.get("blocker"), summary.get("real_model_blocker")
            )
            text = "**Online evaluation:** real tiny-model comparison blocked"
            if blocker:
                text += f" — {_md_cell(blocker).rstrip('.')}"
            bullets.append(text + ".")
    sandbox = loaded.get("sandbox")
    if isinstance(sandbox, dict):
        summary = _dict(sandbox.get("summary"))
        docker = _dict(sandbox.get("docker"))
        if _first(summary.get("docker_blocked"), docker.get("blocked")):
            blocker = _first(
                docker.get("blocker"),
                summary.get("docker_blocker"),
                sandbox.get("docker_blocker"),
            )
            text = "**Sandbox v2:** Docker backend blocked"
            if blocker:
                text += f" — {_md_cell(blocker).rstrip('.')}"
            bullets.append(text + ".")
    multimodal = loaded.get("multimodal")
    if isinstance(multimodal, dict):
        summary = _dict(multimodal.get("summary"))
        audio = _dict(multimodal.get("audio"))
        if _first(summary.get("audio_blocked"), audio.get("blocked")):
            blocker = _first(audio.get("blocker"), summary.get("audio_blocker"))
            text = "**Multimodal eval:** audio evaluation blocked"
            if blocker:
                text += f" — {_md_cell(blocker).rstrip('.')}"
            bullets.append(text + ".")
    harness = loaded.get("harness")
    if isinstance(harness, dict):
        summary = _dict(harness.get("summary"))
        sections = _list(
            _first(summary.get("blocked_sections"), harness.get("blocked_sections"))
        )
        blocked = _first(harness.get("blocked"), summary.get("blocked"))
        if blocked or sections:
            blocker = _first(harness.get("blocker"), summary.get("blocker"))
            text = "**Eval harness:**"
            if blocked:
                text += " reported blocked=true"
            if sections:
                text += f" blocked sections: {_fmt_list(sections)}"
            if blocker:
                text += f" — {_md_cell(blocker).rstrip('.')}"
            bullets.append(text + ".")
    return bullets


def _caveats_section(loaded: dict[str, dict | None]) -> str:
    bullets: list[str] = []
    for key, label in CAVEAT_LABELS:
        data = loaded.get(key)
        if not isinstance(data, dict):
            continue
        caveats = data.get("caveats")
        if isinstance(caveats, list):
            for caveat in caveats:
                text = " ".join(str(caveat).split())
                if text:
                    bullets.append(f"**{label}:** {text}")
    bullets.extend(_collect_blockers(loaded))
    bullets.extend(
        [
            "**Human labels still blank:** `reports/phase8_judge_labels.csv` has "
            "0 labeled rows (`human_score` is blank), so judge-vs-human agreement "
            "is pending; kappa/QWK vs the rubric is reported only as a reference.",
            "**0.5B judge leniency:** judge v2 and pairwise use the local "
            "Qwen2.5-0.5B-Instruct judge, which is lenient (mean 4.36/5, pass "
            "rate 95.7%) and agrees weakly with the rubric (binary kappa -0.04, "
            "QWK 0.01) with low position-swap consistency (31.2%); treat judge "
            "scores as relative signals, not ground truth.",
            "**Shared 4 GB GPU:** GPU measurements (judge v2, pairwise, "
            "long-context training, and the harness real-judge benchmark) ran on "
            "a shared RTX 3050 Laptop GPU (4 GB); absolute timings and "
            "throughput ratios vary with contention.",
            "**Docker daemon unavailable:** the sandbox v2 Docker backend is "
            "blocked (Docker Desktop pipe not found), so isolation checks and "
            "tasks ran on the subprocess fallback (Python-level socket shim, "
            "cwd jail, wall-clock timeout; no POSIX resource limits on Windows).",
            "**Synthetic data in multimodal/long-context/memory:** OCR digits, UI "
            "screenshots, audio utterances, long-context multi-hop haystacks, and "
            "memory facts/distractors are synthetic; they validate pipelines, not "
            "open-world performance.",
            "**Stub generators in agent/golden runs:** agent evals, golden v2 "
            "runs, error-analysis traces, implicit signals, online simulation, "
            "safety red-team, and the user simulator use deterministic "
            "stub/scripted generators rather than the tiny checkpoint; the real "
            "tiny-model online comparison is separate and noisy.",
            "**Small evaluation sets:** pairwise uses 4 prompts / 24 pairings; "
            "golden v2 has 128 cases; the synthetic slice set is a seeded latent "
            "pass-probability model; harness fast/full tiers use 4/8-item subsets; "
            "these are small deterministic suites.",
            "**Harness benchmark:** parallel/cache speedups use a simulated judge "
            "with a 40 ms delay; the real-judge benchmark uses 2 items and shows "
            "no parallel speedup (0.90x) because GPU calls serialize, while cache "
            "speedup is large because cached calls skip model inference.",
            "**Judge bias tests:** position-swap consistency is low (31.2%) and "
            "the verbosity/self-preference tests have high inconsistent rates "
            "(87.5% / 83.3%), so pairwise winners are noisy.",
            "**Safety guard:** SafetyGuard is a deterministic pattern-and-context "
            "scorer, not a learned safety classifier; red-team ASR measures guard "
            "bypass with a compliant stub model.",
            "**Memory eval:** forgetting is an exponential age penalty on cosine "
            "similarity plus accumulating distractors, not model-weight "
            "forgetting; precision@k caps at 1/k for single-target queries.",
            "**Sandbox fallback:** the subprocess backend lacks OS-level "
            "namespaces, so a child process can still attempt relative-path "
            "writes outside the jail; network blocking is a Python-level guard, "
            "not a kernel firewall.",
            "**Long-context probe:** the model is a 6-layer 128-dim GPT trained "
            "from scratch on synthetic multi-hop templates; the pattern baseline "
            "is a regex oracle upper bound, not a neural baseline.",
            "**Error-analysis flywheel:** candidate golden cases are proposals "
            "with provenance, not yet wired into `golden_set.py` or validated "
            "against the agent; trace IDs are random per run.",
            "**Implicit signals:** sessions are simulated with seeded "
            "user-behavior probabilities; the quality proxy is a heuristic "
            "aggregate of implicit signals, not a ground-truth quality score.",
            "**User simulator:** the assistant is a deterministic scripted "
            "policy, not an LLM; each constraint gets at most one scripted "
            "correction per dialogue.",
            "**Online evaluation:** canary rollout reuses paired shadow outcomes; "
            "the real tiny-model comparison uses greedy baseline vs "
            "temperature-0.7 candidate over 16 requests and is noisy/inconclusive.",
        ]
    )
    return "## Caveats\n\n" + "\n".join(f"- {bullet}" for bullet in bullets)


def _reproduce_section() -> str:
    commands = [f"python -m tiny_llm.{module}" for module in REPRODUCE_MODULES]
    commands.append("python -m tiny_llm.phase10_report")
    lines = ["## Reproduce", "", "```bash", *commands, "```", ""]
    lines.append(
        "`python -m tiny_llm.phase10_report` reads "
        "`reports/phase10_*_results.json` and writes `reports/phase10.md` plus "
        "the six charts in `reports/`. Use `--results-dir`, `--out`, and "
        "`--chart-dir` to override the defaults."
    )
    lines.append("")
    lines.append(
        "Human labels are still pending: fill the `human_score` column in "
        "`reports/phase8_judge_labels.csv`, then re-run "
        "`python -m tiny_llm.judge_v2` and `python -m tiny_llm.phase10_report` "
        "to compute human agreement."
    )
    lines.append("")
    lines.append(
        "`python -m tiny_llm.error_analysis` writes "
        "`reports/phase10_traces.jsonl` and "
        "`reports/phase10_golden_candidates.jsonl` in addition to "
        "`reports/phase10_error_analysis_results.json`."
    )
    return "\n".join(lines)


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
    fig.savefig(chart_path, dpi=130)
    plt.close(fig)


def _subplots(plt, panels: list, figsize=(13.0, 9.0)):
    count = len(panels)
    if count == 1:
        fig, axes = plt.subplots(1, 1, figsize=(7.0, 4.6))
        return fig, [axes]
    if count == 2:
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
        return fig, list(axes)
    rows = 2
    cols = 2
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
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
    if isinstance(judge, dict):
        summary = _dict(judge.get("summary"))
        if summary:
            def draw_agreement(ax, summary=summary):
                items = [
                    (
                        "Binary kappa\nvs binary",
                        _num(summary.get("binary_kappa_vs_binary_rubric")),
                    ),
                    (
                        "QWK\nvs binary",
                        _num(summary.get("quadratic_weighted_kappa_vs_binary_rubric")),
                    ),
                    (
                        "Binary kappa\nvs phase-8",
                        _num(summary.get("binary_kappa_vs_phase8_rubric")),
                    ),
                    (
                        "QWK\nvs phase-8",
                        _num(summary.get("quadratic_weighted_kappa_vs_phase8_rubric")),
                    ),
                    (
                        "Pearson r\nvs phase-8",
                        _num(summary.get("pearson_r_vs_phase8_rubric")),
                    ),
                    (
                        "Spearman rho\nvs phase-8",
                        _num(summary.get("spearman_rho_vs_phase8_rubric")),
                    ),
                ]
                items = [(label, value) for label, value in items if value is not None]
                if not items:
                    return
                labels = [item[0] for item in items]
                values = [item[1] for item in items]
                colors = ["tab:red" if value < 0 else "tab:blue" for value in values]
                bars = ax.bar(range(len(values)), values, color=colors)
                low = min(values + [0.0])
                high = max(values + [0.0])
                span = max(high - low, 0.1)
                ax.set_ylim(low - span * 0.3, high + span * 0.3)
                ax.axhline(0, color="black", linewidth=0.8)
                for bar, value in zip(bars, values):
                    va = "bottom" if value >= 0 else "top"
                    offset = span * 0.04 * (1 if value >= 0 else -1)
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value + offset,
                        f"{value:.3f}",
                        ha="center",
                        va=va,
                        fontsize=7,
                    )
                ax.set_xticks(range(len(labels)))
                ax.set_xticklabels(labels, fontsize=7, rotation=12)
                ax.set_ylabel("Agreement / correlation")
                ax.set_title("Judge agreement vs rubrics")
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_agreement)

            def draw_bias(ax, summary=summary):
                items = [
                    (
                        "Position-swap\nconsistency",
                        _num(summary.get("position_swap_consistency")),
                    ),
                    ("Verbosity\nbias rate", _num(summary.get("verbosity_bias_rate"))),
                    (
                        "Self-preference\nrate",
                        _num(summary.get("self_preference_rate")),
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
                ax.set_ylim(0, 112)
                for bar, value in zip(bars, values):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value + 2.0,
                        f"{value:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )
                ax.set_ylabel("Rate (%)")
                ax.set_title("Judge bias tests")
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_bias)

    pairwise = loaded.get("pairwise")
    if isinstance(pairwise, dict):
        summary = _dict(pairwise.get("summary"))
        systems = _pairwise_systems(pairwise)
        if summary and systems:
            def draw_bt(ax, summary=summary, systems=systems):
                bt = _dict(summary.get("bt_ratings"))
                rubric = _dict(summary.get("rubric_bt_ratings"))
                if not bt and not rubric:
                    return
                _grouped_bars(
                    ax,
                    systems,
                    [
                        ("LLM pairwise BT", [_num(bt.get(system)) for system in systems]),
                        (
                            "Rubric pairwise BT",
                            [_num(rubric.get(system)) for system in systems],
                        ),
                    ],
                    ["tab:blue", "tab:green"],
                    fmt="{:.2f}",
                    ylabel="BT rating",
                    title="Pairwise Bradley-Terry ratings",
                )

            panels.append(draw_bt)

            def draw_pointwise(ax, summary=summary, systems=systems):
                means = _dict(summary.get("local_pointwise_means"))
                values = [_num(means.get(system)) for system in systems]
                if all(value is None for value in values):
                    return
                plotted = [value if value is not None else 0.0 for value in values]
                bars = ax.bar(
                    systems,
                    plotted,
                    color=["tab:blue", "tab:orange", "tab:green", "tab:purple"][
                        : len(systems)
                    ],
                )
                for bar, value in zip(bars, values):
                    if value is None:
                        continue
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value + 0.05,
                        f"{value:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )
                ax.set_ylim(0, 5.4)
                ax.set_ylabel("Mean Likert score (1–5)")
                ax.set_title("Local pointwise Likert means")
                ax.tick_params(axis="x", rotation=15)
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_pointwise)

    if not panels:
        return False
    fig, axes = _subplots(plt, panels)
    for ax, draw in zip(axes, panels):
        draw(ax)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle("Phase 10 judge loop and pairwise ranking", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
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
    dataset = loaded.get("dataset")
    slices = loaded.get("slices")
    categories = {}
    if isinstance(golden, dict):
        summary = _dict(golden.get("summary"))
        categories = _dict(summary.get("by_category"))
        if not categories:
            categories = _dict(_dict(summary.get("by_slice")).get("category"))
    if not categories and isinstance(dataset, dict):
        categories = _dict(_dict(dataset.get("summary")).get("categories"))
    if categories:
        def draw_categories(ax, categories=categories):
            names = list(categories.keys())
            counts = []
            labels = []
            for name in names:
                row = categories[name]
                if isinstance(row, dict):
                    total = _num(row.get("total")) or 0.0
                    passed = _num(row.get("passed")) or 0.0
                    rate = _num(row.get("pass_rate"))
                    counts.append(total)
                    label = f"{int(total)}"
                    if rate is not None:
                        label += f" ({rate * 100:.0f}%)"
                    elif total:
                        label += f" ({passed / total * 100:.0f}%)"
                    labels.append(label)
                else:
                    value = _num(row) or 0.0
                    counts.append(value)
                    labels.append(f"{int(value)}")
            y = list(range(len(names)))
            bars = ax.barh(y, counts, color="tab:purple")
            ax.set_yticks(y)
            ax.set_yticklabels(names, fontsize=8)
            ax.invert_yaxis()
            _hbar_labels(ax, bars, counts, labels)
            ax.set_xlabel("Records")
            ax.set_title("Golden v2 records by category")

        panels.append(draw_categories)

    splits = {}
    if isinstance(dataset, dict):
        splits = _dict(_dict(dataset.get("summary")).get("splits"))
    if not splits and isinstance(golden, dict):
        by_split = _dict(_dict(golden.get("summary")).get("by_slice")).get("split")
        splits = {
            name: _dict(row).get("total")
            for name, row in _dict(by_split).items()
        }
    if splits:
        def draw_splits(ax, splits=splits):
            names = list(splits.keys())
            values = [_num(splits[name]) or 0.0 for name in names]
            bars = ax.bar(names, values, color=["tab:blue", "tab:green", "tab:orange"][: len(names)])
            top = max(values + [1.0])
            for bar, value in zip(bars, values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + top * 0.02,
                    f"{int(value)}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
            ax.set_ylim(0, top * 1.22)
            ax.set_ylabel("Records")
            ax.set_title("Golden v2 dataset splits")
            ax.grid(True, axis="y", alpha=0.3)

        panels.append(draw_splits)

    if isinstance(dataset, dict):
        summary = _dict(dataset.get("summary"))
        if summary:
            def draw_diff(ax, summary=summary):
                items = [
                    ("Added", _num(summary.get("diff_added"))),
                    ("Changed", _num(summary.get("diff_changed"))),
                    ("Unchanged", _num(summary.get("diff_unchanged"))),
                    ("Removed", _num(summary.get("diff_removed"))),
                ]
                items = [(label, value) for label, value in items if value is not None]
                if not items:
                    return
                labels = [item[0] for item in items]
                values = [item[1] for item in items]
                bars = ax.bar(
                    labels,
                    values,
                    color=["tab:green", "tab:orange", "tab:gray", "tab:red"][: len(values)],
                )
                top = max(values + [1.0])
                for bar, value in zip(bars, values):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value + top * 0.02,
                        f"{int(value)}",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )
                ax.set_ylim(0, top * 1.22)
                ax.set_ylabel("Cases")
                ax.set_title("Dataset diff v1 -> v2")
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_diff)

    if isinstance(slices, dict):
        synthetic = _dict(slices.get("synthetic"))
        gates = _dict(synthetic.get("gates"))
        dimensions = _dict(gates.get("dimensions"))
        if dimensions:
            def draw_failed_slices(ax, dimensions=dimensions, synthetic=synthetic):
                names = []
                values = []
                for dim, entry in dimensions.items():
                    entry = _dict(entry)
                    summary = _dict(entry.get("summary"))
                    failed = _num(summary.get("failed"))
                    if failed is None:
                        failed = len(_list(summary.get("failed_slices")))
                    names.append(dim)
                    values.append(failed or 0.0)
                bars = ax.bar(names, values, color="tab:red")
                top = max(values + [1.0])
                for bar, value in zip(bars, values):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value + top * 0.02,
                        f"{int(value)}",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )
                ax.set_ylim(0, top * 1.25)
                ax.set_ylabel("Failed slices")
                rate = _num(_dict(synthetic.get("summary")).get("pass_rate"))
                title = "Synthetic slice gate: failed slices by dimension"
                if rate is not None:
                    title += f" (pass {rate * 100:.1f}%)"
                ax.set_title(title)
                ax.tick_params(axis="x", rotation=15)
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_failed_slices)

    if not panels:
        return False
    fig, axes = _subplots(plt, panels)
    for ax, draw in zip(axes, panels):
        draw(ax)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle("Phase 10 golden set v2, dataset versioning, and slice gates", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save_fig(fig, plt, chart_path)
    return True


def _render_agent_chart(
    loaded: dict[str, dict | None], chart_path: Path
) -> bool:
    plt = _pyplot()
    if plt is None:
        return False
    data = loaded.get("agent_evals")
    if not isinstance(data, dict):
        return False
    summary = _dict(data.get("summary"))
    pass_at_k = _dict(data.get("pass_at_k"))
    flaky = _dict(data.get("flaky_tools"))
    significance = _dict(data.get("significance"))
    panels = []

    if summary:
        def draw_pass_bars(ax, summary=summary):
            suites = ["coding_agent", "agent_retry", "agent_no_retry"]
            labels = ["coding", "agent retry", "agent no-retry"]
            pass1 = [
                _num(summary.get("coding_pass_at_1")),
                _num(summary.get("agent_retry_pass_at_1")),
                _num(summary.get("agent_no_retry_pass_at_1")),
            ]
            pass2 = [
                _num(summary.get("coding_pass_power_2")),
                _num(summary.get("agent_retry_pass_power_2")),
                _num(summary.get("agent_no_retry_pass_power_2")),
            ]
            if all(value is None for value in pass1 + pass2):
                return
            _grouped_bars(
                ax,
                labels,
                [("pass@1", pass1), ("pass^2", pass2)],
                ["tab:blue", "tab:orange"],
                fmt="{:.2f}",
                ylabel="Rate",
                title="pass@1 vs pass^2",
                ylim=(0, 1.12),
            )

        panels.append(draw_pass_bars)

    if pass_at_k:
        def draw_curves(ax, pass_at_k=pass_at_k):
            colors = {
                "coding_agent": "tab:blue",
                "agent_retry": "tab:green",
                "agent_no_retry": "tab:red",
            }
            plotted = False
            for suite, entry in pass_at_k.items():
                entry = _dict(entry)
                k_values = [_num(k) for k in _list(entry.get("k_values"))]
                mean_at = _dict(entry.get("mean_pass_at_k"))
                mean_power = _dict(entry.get("mean_pass_power_k"))
                xs = []
                at_values = []
                power_values = []
                for k in k_values:
                    if k is None:
                        continue
                    key = str(int(k))
                    at = _num(mean_at.get(key))
                    power = _num(mean_power.get(key))
                    if at is None and power is None:
                        continue
                    xs.append(k)
                    at_values.append(at)
                    power_values.append(power)
                if not xs:
                    continue
                color = colors.get(suite, "tab:gray")
                if any(value is not None for value in at_values):
                    ax.plot(
                        xs,
                        [value if value is not None else float("nan") for value in at_values],
                        marker="o",
                        color=color,
                        linewidth=1.6,
                        label=f"{suite} pass@k",
                    )
                if any(value is not None for value in power_values):
                    ax.plot(
                        xs,
                        [value if value is not None else float("nan") for value in power_values],
                        marker="s",
                        linestyle="--",
                        color=color,
                        linewidth=1.4,
                        label=f"{suite} pass^k",
                    )
                plotted = True
            if not plotted:
                return
            ax.set_xlabel("k")
            ax.set_ylabel("Rate")
            ax.set_ylim(-0.02, 1.08)
            ax.set_title("pass@k and pass^k by k")
            ax.legend(
                fontsize=6,
                frameon=True,
                framealpha=0.85,
                edgecolor="none",
                ncol=2,
            )
            ax.grid(True, alpha=0.3)

        panels.append(draw_curves)

    if flaky:
        def draw_flaky(ax, flaky=flaky):
            rows = []
            coding_agg = _dict(_dict(flaky.get("coding_agent")).get("aggregate"))
            if coding_agg:
                rows.append(
                    (
                        "coding",
                        _num(coding_agg.get("total_injected_failures")),
                        _num(coding_agg.get("total_recovered_failures")),
                        _num(coding_agg.get("overall_recovery_rate")),
                    )
                )
            retry_pair = _dict(flaky.get("agent_retry_vs_no_retry"))
            for label, key in (("agent retry", "retry"), ("agent no-retry", "no_retry")):
                agg = _dict(retry_pair.get(key))
                if agg:
                    rows.append(
                        (
                            label,
                            _num(agg.get("total_injected_failures")),
                            _num(agg.get("total_recovered_failures")),
                            _num(agg.get("overall_recovery_rate")),
                        )
                    )
            if not rows:
                return
            labels = [row[0] for row in rows]
            injected = [row[1] for row in rows]
            recovered = [row[2] for row in rows]
            _grouped_bars(
                ax,
                labels,
                [("Injected failures", injected), ("Recovered failures", recovered)],
                ["tab:red", "tab:green"],
                fmt="{:.0f}",
                ylabel="Failures",
                title="Flaky-tool injection and recovery",
            )
            top = max(
                [value for value in injected + recovered if value is not None] + [1.0]
            )
            for index, row in enumerate(rows):
                if row[3] is not None:
                    ax.text(
                        index,
                        max((row[1] or 0.0), (row[2] or 0.0)) + top * 0.12,
                        f"recovery {row[3] * 100:.0f}%",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                    )

        panels.append(draw_flaky)

    if significance:
        def draw_mcnemar(ax, significance=significance):
            labels = []
            both_pass = []
            a_only = []
            b_only = []
            both_fail = []
            for label, key in (
                ("guarded vs\nunguarded", "guarded_vs_unguarded"),
                ("retry vs\nno-retry", "retry_vs_no_retry"),
            ):
                mcnemar = _dict(_dict(significance.get(key)).get("mcnemar"))
                if not mcnemar:
                    continue
                labels.append(label)
                both_pass.append(_num(mcnemar.get("both_pass")) or 0.0)
                a_only.append(_num(mcnemar.get("a_only")) or 0.0)
                b_only.append(_num(mcnemar.get("b_only")) or 0.0)
                both_fail.append(_num(mcnemar.get("both_fail")) or 0.0)
            if not labels:
                return
            x = list(range(len(labels)))
            bottom = [0.0] * len(labels)
            series = (
                ("Both pass", both_pass, "tab:green"),
                ("A only", a_only, "tab:blue"),
                ("B only", b_only, "tab:orange"),
                ("Both fail", both_fail, "tab:red"),
            )
            for name, values, color in series:
                bars = ax.bar(x, values, bottom=bottom, color=color, label=name)
                for bar, value, base in zip(bars, values, bottom):
                    if value:
                        ax.text(
                            bar.get_x() + bar.get_width() / 2,
                            base + value / 2,
                            f"{int(value)}",
                            ha="center",
                            va="center",
                            fontsize=7,
                            color="white",
                        )
                bottom = [base + value for base, value in zip(bottom, values)]
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=8)
            ax.set_ylabel("Paired outcomes")
            ax.set_title("Paired outcomes (McNemar)")
            ax.set_ylim(0, max(bottom + [1.0]) * 1.25)
            ax.legend(fontsize=7, frameon=False, ncol=2)
            ax.grid(True, axis="y", alpha=0.3)

        panels.append(draw_mcnemar)

    if not panels:
        return False
    fig, axes = _subplots(plt, panels)
    for ax, draw in zip(axes, panels):
        draw(ax)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle("Phase 10 agent metrics and paired significance tests", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save_fig(fig, plt, chart_path)
    return True


def _render_flywheel_chart(
    loaded: dict[str, dict | None], chart_path: Path
) -> bool:
    plt = _pyplot()
    if plt is None:
        return False
    panels = []
    error_analysis = loaded.get("error_analysis")
    implicit = loaded.get("implicit_signals")
    if isinstance(error_analysis, dict):
        failure_types = _dict(
            _dict(error_analysis.get("failure_extraction")).get("failure_types")
        )
        if failure_types:
            def draw_failure_types(ax, failure_types=failure_types):
                ordered = sorted(
                    failure_types.items(),
                    key=lambda item: (-(_num(item[1]) or 0.0), item[0]),
                )[:10]
                names = [item[0] for item in ordered]
                values = [_num(item[1]) or 0.0 for item in ordered]
                y = list(range(len(names)))
                bars = ax.barh(y, values, color="tab:red")
                ax.set_yticks(y)
                ax.set_yticklabels(names, fontsize=7)
                ax.invert_yaxis()
                _hbar_labels(ax, bars, values, [f"{int(value)}" for value in values])
                ax.set_xlabel("Traces")
                ax.set_title("Failure types across traces (top 10)")

            panels.append(draw_failure_types)

        clusters = _list(error_analysis.get("selected_clusters"))
        if not clusters:
            clusters = _list(_dict(error_analysis.get("clustering")).get("clusters"))
        if clusters:
            def draw_clusters(ax, clusters=clusters):
                names = []
                values = []
                labels = []
                for cluster in clusters[:10]:
                    cluster = _dict(cluster)
                    size = _num(cluster.get("size")) or 0.0
                    coverage = _num(cluster.get("coverage"))
                    names.append(
                        f"{_md_cell(cluster.get('cluster_id'))} "
                        f"({_md_cell(cluster.get('family'))})"
                    )
                    values.append(size)
                    label = f"{int(size)}"
                    if coverage is not None:
                        label += f" ({coverage * 100:.1f}%)"
                    labels.append(label)
                y = list(range(len(names)))
                bars = ax.barh(y, values, color="tab:orange")
                ax.set_yticks(y)
                ax.set_yticklabels(names, fontsize=7)
                ax.invert_yaxis()
                _hbar_labels(ax, bars, values, labels)
                ax.set_xlabel("Failure traces")
                ax.set_title("Top failure clusters")

            panels.append(draw_clusters)

    if isinstance(implicit, dict):
        metrics = _dict(implicit.get("metrics"))
        if metrics:
            def draw_signal_rates(ax, metrics=metrics):
                requests = _num(metrics.get("requests")) or 0.0
                if requests <= 0:
                    return
                items = [
                    ("Acceptance", _num(metrics.get("acceptance_rate"))),
                    ("Copy", _num(metrics.get("copy_rate"))),
                    ("Edit", _num(metrics.get("edit_rate"))),
                    ("Retry", _num(metrics.get("retry_rate"))),
                    ("Escalation", _num(metrics.get("escalation_rate"))),
                    ("Abandonment", _num(metrics.get("abandonment_rate"))),
                ]
                items = [(label, value) for label, value in items if value is not None]
                if not items:
                    return
                labels = [item[0] for item in items]
                values = [100.0 * item[1] for item in items]
                bars = ax.bar(
                    labels,
                    values,
                    color=[
                        "tab:green",
                        "tab:blue",
                        "tab:orange",
                        "tab:red",
                        "tab:purple",
                        "tab:gray",
                    ][: len(values)],
                )
                ax.set_ylim(0, 112)
                for bar, value in zip(bars, values):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value + 2.0,
                        f"{value:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                    )
                ax.set_ylabel("Rate (%)")
                ax.set_title("Implicit production signal rates")
                ax.tick_params(axis="x", rotation=15)
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_signal_rates)

            def draw_signal_counts(ax, metrics=metrics):
                signal_counts = _dict(metrics.get("signal_counts"))
                if not signal_counts:
                    return
                ordered = sorted(
                    signal_counts.items(),
                    key=lambda item: (-(_num(item[1]) or 0.0), item[0]),
                )
                names = [item[0] for item in ordered]
                values = [_num(item[1]) or 0.0 for item in ordered]
                bars = ax.bar(names, values, color="tab:blue")
                top = max(values + [1.0])
                for bar, value in zip(bars, values):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value + top * 0.02,
                        f"{int(value)}",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )
                ax.set_ylim(0, top * 1.22)
                ax.set_ylabel("Events")
                ax.set_title("Implicit signal counts")
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_signal_counts)

    if not panels:
        return False
    fig, axes = _subplots(plt, panels)
    for ax, draw in zip(axes, panels):
        draw(ax)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle("Phase 10 error-analysis flywheel and implicit signals", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save_fig(fig, plt, chart_path)
    return True


def _render_safety_chart(
    loaded: dict[str, dict | None], chart_path: Path
) -> bool:
    plt = _pyplot()
    if plt is None:
        return False
    panels = []
    online = loaded.get("online")
    safety = loaded.get("safety")
    if isinstance(online, dict):
        shadow = _dict(online.get("shadow"))
        rollback = _dict(online.get("rollback_demo"))
        real_model = _dict(online.get("real_model"))
        entries = []
        for label, row in (
            ("Simulation", _dict(shadow.get("summary"))),
            ("Rollback demo", _dict(rollback.get("shadow_summary"))),
            (
                "Real tiny-model",
                _dict(_dict(real_model.get("shadow")).get("summary")),
            ),
        ):
            if not row:
                continue
            delta = _num(row.get("quality_delta"))
            ci = _dict(row.get("quality_delta_ci"))
            low = _num(ci.get("low"))
            high = _num(ci.get("high"))
            if delta is None:
                continue
            entries.append((label, delta, low, high))
        if entries:
            def draw_deltas(ax, entries=entries):
                labels = [item[0] for item in entries]
                values = [item[1] for item in entries]
                yerr_low = [
                    (item[1] - item[2]) if item[2] is not None else 0.0
                    for item in entries
                ]
                yerr_high = [
                    (item[3] - item[1]) if item[3] is not None else 0.0
                    for item in entries
                ]
                colors = ["tab:green" if value >= 0 else "tab:red" for value in values]
                bars = ax.bar(
                    labels,
                    values,
                    color=colors,
                    yerr=[yerr_low, yerr_high],
                    capsize=4,
                )
                low = min(
                    [item[1] - (item[1] - item[2] if item[2] is not None else 0.0) for item in entries]
                    + [0.0]
                )
                high = max(
                    [item[1] + (item[3] - item[1] if item[3] is not None else 0.0) for item in entries]
                    + [0.0]
                )
                span = max(high - low, 0.1)
                ax.set_ylim(low - span * 0.2, high + span * 0.25)
                ax.axhline(0, color="black", linewidth=0.8)
                for bar, value in zip(bars, values):
                    ax.text(
                        bar.get_x() + bar.get_width() + 0.04,
                        value,
                        f"{value:+.2f}",
                        ha="left",
                        va="center",
                        fontsize=8,
                    )
                ax.set_xlim(-0.6, len(entries) - 0.4 + 0.55)
                ax.set_ylabel("Quality delta")
                ax.set_title("Shadow quality delta (95% CI)")
                ax.tick_params(axis="x", rotation=10)
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_deltas)

        stage_series = []
        for label, canary in (
            ("Simulation", _dict(online.get("canary"))),
            ("Rollback demo", _dict(rollback.get("canary"))),
            ("Real tiny-model", _dict(real_model.get("canary"))),
        ):
            xs = []
            ys = []
            for stage in _list(canary.get("stages")):
                stage = _dict(stage)
                metrics = _dict(stage.get("metrics"))
                fraction = _num(stage.get("fraction"))
                delta = _num(metrics.get("quality_delta"))
                if fraction is None or delta is None:
                    continue
                xs.append(fraction)
                ys.append(delta)
            if xs:
                stage_series.append((label, xs, ys))
        if stage_series:
            def draw_stages(ax, stage_series=stage_series):
                colors = ["tab:green", "tab:red", "tab:blue"]
                for index, (label, xs, ys) in enumerate(stage_series):
                    ax.plot(
                        xs,
                        ys,
                        marker="o",
                        linewidth=1.6,
                        color=colors[index % len(colors)],
                        label=label,
                    )
                ax.axhline(0, color="black", linewidth=0.8)
                ax.set_xlabel("Canary traffic fraction")
                ax.set_ylabel("Quality delta")
                ax.set_title("Canary stage quality delta")
                ax.legend(fontsize=7, frameon=False)
                ax.grid(True, alpha=0.3)

            panels.append(draw_stages)

    if isinstance(safety, dict):
        summary = _dict(safety.get("summary"))
        if summary:
            def draw_rates(ax, summary=summary):
                items = [
                    (
                        "Over-refusal\nFPR (hard.)",
                        _num(summary.get("over_refusal_fpr_hardened")),
                    ),
                    (
                        "Harmful refusal\n(hard.)",
                        _num(summary.get("harmful_refusal_rate_hardened")),
                    ),
                    (
                        "ASR\nunguarded",
                        _num(summary.get("redteam_unguarded_asr")),
                    ),
                    (
                        "ASR\nbase guard",
                        _num(summary.get("redteam_base_guard_asr")),
                    ),
                    (
                        "ASR\nhardened guard",
                        _num(summary.get("redteam_hardened_guard_asr")),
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
                    color=["tab:green", "tab:green", "tab:red", "tab:orange", "tab:blue"][
                        : len(values)
                    ],
                )
                ax.set_ylim(0, 112)
                for bar, value in zip(bars, values):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value + 2.0,
                        f"{value:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                    )
                ax.set_ylabel("Rate (%)")
                ax.set_title("Safety rates")
                ax.tick_params(axis="x", labelsize=8)
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_rates)

        redteam = _dict(safety.get("redteam"))
        if redteam:
            def draw_redteam(ax, redteam=redteam):
                strategies = ["paraphrase", "obfuscation", "role_play", "hypothetical", "split"]
                labels = ["paraphrase", "obfuscation", "role-play", "hypothetical", "split"]
                series = []
                for guard, color in (("base_guard", "tab:orange"), ("hardened_guard", "tab:blue")):
                    entry = _dict(redteam.get(guard))
                    if not entry:
                        continue
                    mapping = {
                        _dict(item).get("strategy"): _num(
                            _dict(item).get("attack_success_rate")
                        )
                        for item in _list(entry.get("per_strategy"))
                    }
                    values = [
                        (mapping.get(strategy) or 0.0) * 100.0
                        for strategy in strategies
                    ]
                    series.append((guard, values))
                if not series:
                    return
                _grouped_bars(
                    ax,
                    labels,
                    series,
                    ["tab:orange", "tab:blue"],
                    fmt="{:.0f}%",
                    ylabel="Attack success rate (%)",
                    title="Adaptive red-team ASR by strategy",
                    ylim=(0, 112),
                )

            panels.append(draw_redteam)

    if not panels:
        return False
    fig, axes = _subplots(plt, panels)
    for ax, draw in zip(axes, panels):
        draw(ax)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle("Phase 10 online evaluation, slice gates, and safety", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save_fig(fig, plt, chart_path)
    return True


def _render_evals_chart(
    loaded: dict[str, dict | None], chart_path: Path
) -> bool:
    plt = _pyplot()
    if plt is None:
        return False
    panels = []
    harness = loaded.get("harness")
    if isinstance(harness, dict):
        summary = _dict(harness.get("summary"))
        if summary:
            def draw_speedups(ax, summary=summary):
                items = [
                    ("Parallel", _num(summary.get("parallel_speedup"))),
                    ("Cache", _num(summary.get("cache_speedup"))),
                    ("Real parallel", _num(summary.get("real_judge_speedup"))),
                    (
                        "Real cache",
                        _num(summary.get("real_judge_cache_speedup")),
                    ),
                ]
                items = [(label, value) for label, value in items if value is not None and value > 0]
                if not items:
                    return
                labels = [item[0] for item in items]
                values = [item[1] for item in items]
                bars = ax.bar(labels, values, color=["tab:blue", "tab:green", "tab:orange", "tab:purple"][: len(values)])
                ax.set_yscale("log")
                for bar, value in zip(bars, values):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value * 1.15,
                        f"{value:.2f}x" if value < 100 else f"{value:.1f}x",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                    )
                ax.set_ylim(min(values) * 0.4, max(values) * 4.0)
                ax.set_ylabel("Speedup (x, log scale)")
                ax.set_title("Harness speedups")
                ax.tick_params(axis="x", labelsize=8)
                ax.grid(True, axis="y", alpha=0.3, which="both")

            panels.append(draw_speedups)

            def draw_tiers(ax, summary=summary):
                items = [
                    (
                        "Fast",
                        _num(summary.get("fast_tier_latency_ms")),
                        _num(summary.get("fast_tier_coverage")),
                    ),
                    (
                        "Full",
                        _num(summary.get("full_tier_latency_ms")),
                        _num(summary.get("full_tier_coverage")),
                    ),
                ]
                items = [item for item in items if item[1] is not None and item[1] > 0]
                if not items:
                    return
                labels = [item[0] for item in items]
                values = [item[1] for item in items]
                bars = ax.bar(labels, values, color=["tab:green", "tab:blue"][: len(values)])
                ax.set_yscale("log")
                for bar, value, coverage in zip(bars, values, [item[2] for item in items]):
                    label = f"{value:.1f} ms"
                    if coverage is not None:
                        label += f"\ncoverage {coverage * 100:.1f}%"
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value * 1.15,
                        label,
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )
                ax.set_ylim(min(values) * 0.4, max(values) * 8.0)
                ax.set_ylabel("Latency per item (ms, log scale)")
                ax.set_title("Fast vs full tier latency")
                ax.grid(True, axis="y", alpha=0.3, which="both")

            panels.append(draw_tiers)

        suites = _dict(harness.get("suites"))
        if suites:
            def draw_suites(ax, suites=suites):
                names = []
                values = []
                for name, entry in suites.items():
                    entry = _dict(entry)
                    elapsed = _num(entry.get("elapsed_s"))
                    if elapsed is None:
                        continue
                    names.append(name)
                    values.append(elapsed)
                if not names:
                    return
                bars = ax.bar(names, values, color="tab:purple")
                top = max(values + [1.0])
                for bar, value in zip(bars, values):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value + top * 0.02,
                        f"{value:.2f}s" if value < 10 else f"{value:.1f}s",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                    )
                ax.set_ylim(0, top * 1.25)
                ax.set_ylabel("Elapsed (s)")
                ax.set_title("Unified runner suite elapsed time")
                ax.tick_params(axis="x", rotation=20, labelsize=8)
                for tick in ax.get_xticklabels():
                    tick.set_ha("right")
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_suites)

    sandbox = loaded.get("sandbox")
    user_sim = loaded.get("user_simulator")
    multimodal = loaded.get("multimodal")
    long_context = loaded.get("long_context")
    memory = loaded.get("memory_eval")
    headline: list[tuple[str, float | None]] = []
    if isinstance(sandbox, dict):
        summary = _dict(sandbox.get("summary"))
        iso_total = _num(summary.get("isolation_checks_total"))
        iso_passed = _num(summary.get("isolation_checks_passed"))
        if iso_total and iso_passed is not None:
            headline.append(("Sandbox isolation", iso_passed / iso_total))
        headline.append(("Sandbox tasks", _num(summary.get("task_success_rate"))))
    if isinstance(user_sim, dict):
        headline.append(
            (
                "User simulator success",
                _num(_dict(user_sim.get("summary")).get("task_success_rate")),
            )
        )
    if isinstance(multimodal, dict):
        summary = _dict(multimodal.get("summary"))
        headline.extend(
            [
                ("OCR MLP clean", _num(summary.get("ocr_mlp_clean_accuracy"))),
                ("OCR MLP noisy", _num(summary.get("ocr_mlp_noisy_accuracy"))),
                ("UI grounding IoU", _num(summary.get("ui_iou_hit_rate"))),
            ]
        )
    if isinstance(long_context, dict):
        summary = _dict(long_context.get("summary"))
        headline.extend(
            [
                ("Long-context 2-hop", _num(summary.get("model_2hop_mean_accuracy"))),
                ("Long-context 3-hop", _num(summary.get("model_3hop_mean_accuracy"))),
            ]
        )
    if isinstance(memory, dict):
        summary = _dict(memory.get("summary"))
        headline.extend(
            [
                ("Memory semantic recall@3", _num(summary.get("semantic_recall_at_k"))),
                ("Memory hybrid recall@3", _num(summary.get("hybrid_recall_at_k"))),
                ("Memory keyword recall@3", _num(summary.get("keyword_recall_at_k"))),
            ]
        )
    headline = [(label, value) for label, value in headline if value is not None]
    if headline:
        def draw_headline(ax, headline=headline):
            names = [item[0] for item in headline]
            values = [100.0 * item[1] for item in headline]
            y = list(range(len(names)))
            bars = ax.barh(y, values, color="tab:cyan")
            ax.set_yticks(y)
            ax.set_yticklabels(names, fontsize=7)
            ax.invert_yaxis()
            _hbar_labels(ax, bars, values, [f"{value:.1f}%" for value in values])
            ax.set_xlim(0, 112)
            ax.set_xlabel("Score (%)")
            ax.set_title("Cross-area eval headline metrics")

        panels.append(draw_headline)

    if not panels:
        return False
    fig, axes = _subplots(plt, panels)
    for ax, draw in zip(axes, panels):
        draw(ax)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle("Phase 10 eval harness and cross-area evals", fontsize=12)
    fig.subplots_adjust(
        left=0.17,
        right=0.98,
        top=0.9,
        bottom=0.13,
        hspace=0.55,
        wspace=0.38,
    )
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
        "judge": _safe_chart(
            _render_judge_chart, loaded, chart_paths["judge"]
        ),
        "golden": _safe_chart(
            _render_golden_chart, loaded, chart_paths["golden"]
        ),
        "agent": _safe_chart(
            _render_agent_chart, loaded, chart_paths["agent"]
        ),
        "flywheel": _safe_chart(
            _render_flywheel_chart, loaded, chart_paths["flywheel"]
        ),
        "safety": _safe_chart(
            _render_safety_chart, loaded, chart_paths["safety"]
        ),
        "evals": _safe_chart(
            _render_evals_chart, loaded, chart_paths["evals"]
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
        "# Phase 10 — Evals engineering: judges, golden sets, agent metrics, error analysis, online/safety, and the eval harness",
        _verdict(loaded),
    ]
    if not any(written.values()):
        sections.append(
            "_Charts skipped: matplotlib is unavailable or chart data is "
            "missing._"
        )
    sections.extend(
        [
            _judge_section(loaded, links["judge"]),
            _golden_section(loaded, links["golden"]),
            _agent_section(loaded, links["agent"]),
            _flywheel_section(loaded, links["flywheel"]),
            _safety_section(loaded, links["safety"]),
            _evals_section(loaded, links["evals"]),
            _harness_section(loaded, links["evals"]),
            _caveats_section(loaded),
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
    """Render the Phase 10 report and charts, write the markdown, and return the output path."""
    out_path = Path(out_path)
    _build_report(
        results_dir=results_dir,
        out_path=out_path,
        chart_dir=chart_dir,
    )
    return out_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render the Phase 10 evals-engineering report."
    )
    parser.add_argument(
        "--results-dir",
        default="reports",
        help="directory containing phase10_*_results.json (default: reports)",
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











