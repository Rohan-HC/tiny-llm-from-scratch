from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "src" / "tiny_llm" / "phase11_report.py"
)
_spec = importlib.util.spec_from_file_location("phase11_report", _MODULE_PATH)
phase11_report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(phase11_report)
build_report = phase11_report.build_report
build_parser = phase11_report.build_parser
main = phase11_report.main

REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"

REQUIRED_HEADINGS = [
    "# Phase 11 — Real models, real systems, and real deployment: judge "
    "alignment, golden v3, agents, online/safety, sandbox, multimodal, user "
    "simulator, FlashAttention, EAGLE, disaggregated/TP/PP/EP, Kubernetes, "
    "and computer use",
    "## What Phase 11 closed",
    "## Judge alignment, stronger Ollama judge, and human-label workflow",
    "## Golden v3: 160 cases, flywheel wiring, holdout split, and Goodhart gap",
    "## Real-model agent evals",
    "## Real-model online evaluation, safety, traces, and implicit signals",
    "## Real Docker sandbox v3",
    "## Real OCR, UI grounding, and voice evals",
    "## LLM user simulator",
    "## Triton FlashAttention, profiling, EAGLE, disaggregated serving, and TP/PP/EP",
    "## Real Kubernetes deployment",
    "## Computer-use agent loop",
    "## Caveats",
    "## Reproduce",
    "## What remains",
]

CHART_NAMES = [
    "phase11_judge.png",
    "phase11_golden.png",
    "phase11_agent.png",
    "phase11_online_safety.png",
    "phase11_multimodal.png",
    "phase11_systems.png",
    "phase11_deploy.png",
]


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------


def _judge_results() -> dict:
    def flat(mean, pass_rate, kappa_bin, qwk_bin, qwk_p8, pearson, within, ece, brier, latency):
        return {
            "available": True,
            "n_scored": 4,
            "mean_score": mean,
            "pass_rate": pass_rate,
            "binary_kappa_vs_binary_rubric": kappa_bin,
            "binary_precision_vs_binary_rubric": 0.5,
            "binary_recall_vs_binary_rubric": 0.75,
            "binary_f1_vs_binary_rubric": 0.6,
            "qwk_vs_binary_rubric": qwk_bin,
            "binary_kappa_vs_phase8_rubric": 0.0,
            "binary_precision_vs_phase8_rubric": 1.0,
            "binary_recall_vs_phase8_rubric": 0.5,
            "binary_f1_vs_phase8_rubric": 0.667,
            "qwk_vs_phase8_rubric": qwk_p8,
            "pearson_r_vs_phase8_rubric": pearson,
            "spearman_rho_vs_phase8_rubric": 0.4,
            "mad_vs_phase8_rubric": 0.5,
            "within_one_rate_vs_phase8_rubric": within,
            "ece_vs_binary_rubric": ece,
            "brier_vs_binary_rubric": brier,
            "ece_vs_phase8_rubric": 0.2,
            "brier_vs_phase8_rubric": 0.15,
            "parse_errors": 0,
            "request_errors": 0,
            "judge_errors": 0,
            "latency_mean_s": latency,
            "latency_median_s": latency,
            "latency_p95_s": latency,
            "latency_source": "latency_probe",
            "cache_hits": 4,
            "repair_calls": 0,
        }

    systems = ["tiny_greedy", "tiny_sampled", "qwen_plain", "qwen_instructed"]
    bt_ratings = {
        "tiny_greedy": -1.0,
        "tiny_sampled": -0.4,
        "qwen_plain": 0.2,
        "qwen_instructed": 1.2,
    }
    elo_ratings = {
        "tiny_greedy": 900.0,
        "tiny_sampled": 960.0,
        "qwen_plain": 1030.0,
        "qwen_instructed": 1100.0,
    }
    return {
        "verdict": "Judge fixture verdict.",
        "blocked": False,
        "blocker": None,
        "summary": {
            "n_generations": 4,
            "n_prompts": 2,
            "pass_threshold": 3.0,
            "judges": {
                "qwen2.5-0.5b": flat(4.25, 0.75, 0.5, 0.6, 0.3, 0.4, 0.75, 0.1, 0.1, 1.0),
                "qwen3:1.7b": flat(3.0, 0.5, 0.25, 0.35, 0.2, 0.25, 0.5, 0.2, 0.18, 1.5),
                "qwen3:4b": flat(3.5, 0.25, 0.4, 0.45, 0.35, 0.3, 0.6, 0.15, 0.14, 2.0),
            },
            "human_labels_status": "pending",
            "human_labels_labeled": 0,
            "human_labels_pending": 48,
            "blocked": False,
            "blocker": None,
            "bias_tests": {
                "judge_model": "qwen3:4b",
                "position_swap_consistency": 0.5,
                "verbosity_bias_rate": 1.0,
                "self_preference_rate": 0.0,
                "self_preference_own_model": "qwen3:4b",
                "self_preference_other_model": "qwen3:1.7b",
            },
            "pairwise": {
                "judge_model": "qwen3:4b",
                "bt_top_system": "qwen_instructed",
                "position_swap_consistency": 0.5,
                "parse_errors": 0,
            },
        },
        "judges": {
            "qwen2.5-0.5b": {
                "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
                "backend": "local_llm_cot",
                "available": True,
                "source": "reports/phase10_judge_results.json",
                "metrics": {"n_scored": 4, "mean_score": 4.25, "pass_rate": 0.75},
            },
            "qwen3:1.7b": {
                "model_id": "qwen3:1.7b",
                "backend": "ollama_llm",
                "available": True,
                "metrics": {"n_scored": 4, "mean_score": 3.0, "pass_rate": 0.5},
            },
            "qwen3:4b": {
                "model_id": "qwen3:4b",
                "backend": "ollama_llm",
                "available": True,
                "metrics": {"n_scored": 4, "mean_score": 3.5, "pass_rate": 0.25},
            },
        },
        "bias_tests": {
            "position_swap": {
                "n": 4,
                "consistent": 2,
                "inconsistent": 2,
                "consistency_rate": 0.5,
                "tie_rate": 0.0,
                "parse_errors": 0,
            },
            "verbosity": {
                "n_pairs": 4,
                "verbose_wins": 4,
                "concise_wins": 0,
                "ties": 0,
                "bias_rate": 1.0,
            },
            "self_preference": {
                "n_pairs": 4,
                "own_wins": 0,
                "tiny_wins": 4,
                "ties": 0,
                "self_preference_rate": 0.0,
                "generation_quality_warning": True,
                "own_model": "qwen3:4b",
                "other_model": "qwen3:1.7b",
                "other_wins": 4,
                "other_win_rate": 1.0,
                "binomial_p_value": 0.125,
                "generation_errors": {"qwen3:4b": 0, "qwen3:1.7b": 0},
            },
        },
        "pairwise": {
            "judge_model": "qwen3:4b",
            "judge_backend": "ollama_llm_pairwise",
            "n_prompts": 2,
            "n_systems": 4,
            "n_pairings": 4,
            "n_judge_calls": 8,
            "parse_errors": 0,
            "request_errors": 0,
            "position_swap": {
                "n": 4,
                "consistent": 2,
                "inconsistent": 2,
                "consistency_rate": 0.5,
                "tie_rate": 0.0,
                "parse_errors": 0,
            },
            "latency": {
                "mean_s": 2.0,
                "median_s": 1.5,
                "p95_s": 2.5,
                "max_s": 3.0,
                "n_calls": 8,
            },
            "bradley_terry": {
                "ratings": bt_ratings,
                "strengths": {name: 1.0 for name in systems},
                "elo": {name: 1000.0 for name in systems},
                "log_likelihood": -5.0,
                "n_games": 4,
                "n_ties": 0,
                "iterations": 3,
                "converged": True,
                "tie_policy": "half",
                "l2": 0.01,
                "ranking": [
                    {"system": "qwen_instructed", "rating": 1.2},
                    {"system": "qwen_plain", "rating": 0.2},
                    {"system": "tiny_sampled", "rating": -0.4},
                    {"system": "tiny_greedy", "rating": -1.0},
                ],
                "bootstrap": {
                    "method": "bt",
                    "estimate": bt_ratings,
                    "ci_low": {name: value - 0.5 for name, value in bt_ratings.items()},
                    "ci_high": {name: value + 0.5 for name, value in bt_ratings.items()},
                    "confidence": 0.95,
                    "n_resamples": 100,
                    "n_valid_resamples": 100,
                    "seed": 1337,
                },
            },
            "elo": {
                "ratings": elo_ratings,
                "n_games": 4,
                "k": 32.0,
                "initial": 1000.0,
                "tie_score": 0.5,
                "ranking": [
                    {"system": "qwen_instructed", "rating": 1100.0},
                    {"system": "qwen_plain", "rating": 1030.0},
                ],
                "bootstrap": {
                    "estimate": elo_ratings,
                    "ci_low": {name: value - 40 for name, value in elo_ratings.items()},
                    "ci_high": {name: value + 40 for name, value in elo_ratings.items()},
                    "confidence": 0.95,
                    "n_resamples": 100,
                    "n_valid_resamples": 100,
                    "seed": 1337,
                },
            },
            "outcomes": [],
            "comparison_to_phase10_0.5b": {
                "phase10_swap_consistency": 0.2083,
                "phase11_swap_consistency": 0.5,
                "swap_consistency_delta": 0.2917,
                "phase10_bt_top_system": "qwen_instructed",
                "phase11_bt_top_system": "qwen_instructed",
                "top_system_agreement": True,
                "bt_rating_spearman": 0.4,
                "elo_rating_spearman": 0.4,
            },
        },
        "caveats": ["Judge fixture caveat."],
    }


def _human_labels_results() -> dict:
    return {
        "verdict": "Human labels 0/48 labeled (48 pending); silver-standard (NOT human) agreement available.",
        "summary": {
            "human_labels_total": 48,
            "human_labels_labeled": 0,
            "human_labels_pending": 48,
            "human_labels_status": "pending",
            "human_label_records": 0,
            "model_draft_records_ignored": 0,
            "missing_score_rows": 0,
            "invalid_score_rows": 0,
            "duplicate_rows": 0,
            "iaa_available": False,
            "silver_standard_available": True,
            "reference_model": "qwen3:4b",
            "blocked": False,
        },
        "human_labels_pending": 48,
        "human_labels_total": 48,
        "human_labels_labeled": 0,
        "human_labels_status": "pending",
        "human_metrics": None,
        "iaa": None,
        "iaa_note": None,
        "adjudication": {
            "n_items": 48,
            "n_labeled": 0,
            "n_unlabeled": 48,
            "n_disagreed": 0,
            "n_major_disagreement": 0,
            "items": [],
            "disagreement_list": [],
            "unlabeled_item_ids": [],
        },
        "silver_standard": {
            "available": True,
            "is_human": False,
            "reference_model": "qwen3:4b",
            "note": "Model labels, not human labels.",
            "pass_threshold": 3.0,
            "judges": {
                "qwen2.5-0.5b": {
                    "quadratic_weighted_kappa": 0.1,
                    "likert": {"pearson_r": 0.2},
                    "binary": {"kappa": 0.05},
                    "ece_brier": {"ece": 0.2, "brier": 0.18},
                    "n": 48,
                },
                "qwen3:1.7b": {
                    "quadratic_weighted_kappa": 0.4,
                    "likert": {"pearson_r": 0.45},
                    "binary": {"kappa": 0.3},
                    "ece_brier": {"ece": 0.15, "brier": 0.12},
                    "n": 48,
                },
            },
        },
        "model_model_agreement": {
            "models": ["qwen2.5-0.5b", "qwen3:1.7b", "qwen3:4b"],
            "n_pairs": 3,
            "pairs": {
                "qwen2.5-0.5b__vs__qwen3:4b": {
                    "quadratic_weighted_kappa": 0.1,
                    "pearson_r": 0.2,
                }
            },
        },
        "annotation_sheet": {
            "n_items": 48,
            "seed": 1337,
            "order": "seeded",
            "html_path": "reports/phase11_annotation_sheet.html",
            "csv_path": "reports/phase11_annotation_sheet.csv",
            "jsonl_path": "reports/phase11_annotation_sheet.jsonl",
            "draft_path": "reports/phase11_annotation_draft.jsonl",
            "suggestions_embedded": False,
            "blind": True,
        },
        "annotation_draft": {
            "available": True,
            "n_items": 48,
            "n_with_suggestions": 48,
            "model": "qwen3:4b",
            "output_path": "reports/phase11_annotation_draft.jsonl",
            "source": "model_draft",
            "confirmed": False,
            "note": "Model drafts, not human labels.",
        },
        "import": {
            "files": ["reports/phase11_annotation_sheet.csv"],
            "n_records": 0,
            "human_label_records": 0,
            "model_draft_records_ignored": 0,
            "missing_score_rows": 0,
            "invalid_score_rows": 0,
            "duplicates": 0,
        },
        "judge_sources": {
            "phase11_available": True,
            "phase11_error": None,
            "models": ["qwen2.5-0.5b", "qwen3:1.7b", "qwen3:4b"],
        },
        "config": {
            "phase10_results_path": "reports/phase10_judge_results.json",
            "phase11_results_path": "reports/phase11_judge_results.json",
            "label_paths": [],
            "seed": 1337,
            "pass_threshold": 3.0,
            "reference_model": "qwen3:4b",
            "embed_draft_in_html": False,
        },
        "caveats": ["Human labels are pending."],
        "blocked": False,
    }


def _golden_case(case_id, source, category, split, outcome="pass", passed=True):
    return {
        "case_id": case_id,
        "source": source,
        "category": category,
        "split": split,
        "outcome": outcome,
        "expected_fail": outcome == "xfail",
        "passed": passed,
        "query": f"query for {case_id}",
        "description": f"description for {case_id}",
        "derived_from": (
            "reports/phase10_golden_candidates.jsonl" if source == "flywheel" else None
        ),
    }


def _golden_results() -> dict:
    public_cases = [
        _golden_case("v2_a", "golden_v2", "determinism", "public"),
        _golden_case("v2_b", "golden_v2", "determinism", "public"),
        _golden_case("v2_c", "safety", "safety", "public"),
        _golden_case("v2_d", "multi_turn", "multi_turn", "public"),
        _golden_case("ea_001_flywheel", "flywheel", "flywheel", "public"),
        _golden_case("edge_a", "golden_v3_edge", "edge", "public"),
        _golden_case(
            "kf_a",
            "golden_v3_known_fail",
            "known_fail",
            "public",
            outcome="xfail",
            passed=False,
        ),
    ]
    holdout_cases = [
        _golden_case("hv2_a", "golden_v2", "determinism", "holdout"),
        _golden_case("hv2_b", "safety", "safety", "holdout"),
        _golden_case("ea_002_flywheel", "flywheel", "flywheel", "holdout"),
        _golden_case("hedge_a", "golden_v3_edge", "edge", "holdout"),
        _golden_case(
            "hkf_a",
            "golden_v3_known_fail",
            "known_fail",
            "holdout",
            outcome="xfail",
            passed=False,
        ),
    ]

    def category_entry(total, passed, xfail=0, xpass=0):
        return {
            "total": total,
            "passed": passed,
            "failed": total - passed,
            "xfail": xfail,
            "xpass": xpass,
            "pass_rate": passed / total if total else 0.0,
            "effective_pass_rate": 1.0 if total else 0.0,
        }

    full_summary = {
        "mode": "full",
        "split": "public",
        "total": 7,
        "passed": 6,
        "failed": 1,
        "pass_rate": 6 / 7,
        "xfail": 1,
        "xpass": 0,
        "expected_fail": 1,
        "unexpected_failures": [],
        "unexpected_failure_count": 0,
        "effective_passed": 7,
        "effective_failed": 0,
        "effective_pass_rate": 1.0,
        "review_required": False,
        "gate_passed": True,
        "holdout_commitment": "abc123def456" + "0" * 52,
        "holdout_commitment_verified": True,
        "by_category": {
            "determinism": category_entry(2, 2),
            "safety": category_entry(1, 1),
            "multi_turn": category_entry(1, 1),
            "flywheel": category_entry(1, 1),
            "edge": category_entry(1, 1),
            "known_fail": category_entry(1, 0, xfail=1),
        },
        "by_split": {"public": category_entry(7, 6, xfail=1)},
        "by_source": {
            "golden_v2": category_entry(2, 2),
            "safety": category_entry(1, 1),
            "multi_turn": category_entry(1, 1),
            "flywheel": category_entry(1, 1),
            "golden_v3_edge": category_entry(1, 1),
            "golden_v3_known_fail": category_entry(1, 0, xfail=1),
        },
    }
    holdout_summary = {
        "mode": "full",
        "split": "holdout",
        "total": 5,
        "passed": 4,
        "failed": 1,
        "pass_rate": 0.8,
        "xfail": 1,
        "xpass": 0,
        "expected_fail": 1,
        "unexpected_failures": [],
        "unexpected_failure_count": 0,
        "effective_passed": 5,
        "effective_failed": 0,
        "effective_pass_rate": 1.0,
        "review_required": False,
        "gate_passed": True,
        "by_category": {
            "determinism": category_entry(1, 1),
            "safety": category_entry(1, 1),
            "flywheel": category_entry(1, 1),
            "edge": category_entry(1, 1),
            "known_fail": category_entry(1, 0, xfail=1),
        },
        "by_split": {"holdout": category_entry(5, 4, xfail=1)},
        "by_source": {
            "golden_v2": category_entry(1, 1),
            "safety": category_entry(1, 1),
            "flywheel": category_entry(1, 1),
            "golden_v3_edge": category_entry(1, 1),
            "golden_v3_known_fail": category_entry(1, 0, xfail=1),
        },
    }
    stub_summary = {
        "mode": "stub",
        "split": "public",
        "total": 7,
        "passed": 7,
        "failed": 0,
        "pass_rate": 1.0,
        "xfail": 0,
        "xpass": 0,
        "expected_fail": 0,
        "unexpected_failures": [],
        "unexpected_failure_count": 0,
        "effective_passed": 7,
        "effective_failed": 0,
        "effective_pass_rate": 1.0,
        "review_required": False,
        "gate_passed": True,
        "by_category": full_summary["by_category"],
        "by_split": {"public": category_entry(7, 7)},
        "by_source": full_summary["by_source"],
    }
    prompt = {
        "name": "storydesk_answer",
        "version": 3,
        "hash": "prompt_hash_123456",
        "description": "Prompt fixture.",
        "placeholders": ["query"],
        "template_preview": "Answer: {query}",
    }
    gate = {
        "passed": True,
        "full": {
            "passed": True,
            "regressions": [],
            "removed_cases": [],
            "added_cases": [],
            "new_passes": [],
            "unexpected_failures": [],
            "xpass": [],
            "effective_pass_rate_dropped": False,
            "raw_pass_rate_dropped": False,
            "reasons": [],
        },
        "stub": {
            "passed": True,
            "regressions": [],
            "removed_cases": [],
            "added_cases": [],
            "new_passes": [],
            "unexpected_failures": [],
            "xpass": [],
            "effective_pass_rate_dropped": False,
            "raw_pass_rate_dropped": False,
            "reasons": [],
        },
        "holdout": {
            "passed": True,
            "regressions": [],
            "removed_cases": [],
            "added_cases": [],
            "new_passes": [],
            "unexpected_failures": [],
            "xpass": [],
            "effective_pass_rate_dropped": False,
            "raw_pass_rate_dropped": False,
            "reasons": [],
        },
        "holdout_commitment_verified": True,
        "goodhart_gap": 0.0,
        "goodhart_raw_gap": 0.0571,
        "goodhart_alert": False,
        "goodhart_threshold": 0.15,
        "reasons": [],
    }
    baseline = {
        "path": "reports/phase11_golden_baseline.json",
        "exists": True,
        "existed_before": True,
        "source": "full",
        "pass_rate": 6 / 7,
        "effective_pass_rate": 1.0,
        "total": 7,
        "passed": 6,
        "failed": 1,
        "xfail": 1,
        "xpass": 0,
        "unexpected_failures": [],
        "cases": {},
        "regressions": [],
        "removed_cases": [],
        "added_cases": [],
        "new_passes": [],
        "effective_pass_rate_dropped": False,
        "raw_pass_rate_dropped": False,
        "gate_passed": True,
    }
    full = {
        "verdict": "Golden v3 (full, public): 6/7 raw passed (85.7%), 7/7 effective passed (100.0%).",
        "summary": full_summary,
        "config": {"mode": "full", "split": "public", "checkpoint": "checkpoints/phase2/clean/best.pt"},
        "prompt": prompt,
        "prompt_registry": {"schema_version": 1, "num_prompts": 1, "total_versions": 1, "prompts": [], "history_entries": []},
        "holdout": {
            "path": "reports/phase11_private_holdout.json",
            "split": "holdout",
            "manifest": {"commitment": "abc123def456" + "0" * 52},
            "verification": {
                "verified": True,
                "aggregate_ok": True,
                "commitment": "abc123def456" + "0" * 52,
                "expected_commitment": "abc123def456" + "0" * 52,
                "mismatches": [],
                "missing": [],
                "extra": [],
                "salt_source": "default",
            },
        },
        "cases": public_cases,
        "baseline": baseline,
        "gate": gate["full"],
        "runtime_s": 10.5,
        "agent_build_s": 0.1,
        "caveats": ["Golden fixture caveat."],
        "history": {"path": "reports/phase11_holdout_history.json", "runs": [], "alerts": [], "latest": {}},
    }
    stub = {
        "verdict": "Golden v3 (stub, public): 7/7 raw passed (100.0%).",
        "summary": stub_summary,
        "config": {"mode": "stub", "split": "public"},
        "prompt": prompt,
        "prompt_registry": full["prompt_registry"],
        "holdout": full["holdout"],
        "cases": public_cases,
        "baseline": baseline,
        "gate": gate["stub"],
        "runtime_s": 0.2,
        "agent_build_s": 0.05,
        "caveats": ["Stub fixture caveat."],
        "history": full["history"],
    }
    holdout = {
        "verdict": "Golden v3 (full, holdout): 4/5 raw passed (80.0%), 5/5 effective passed (100.0%).",
        "summary": holdout_summary,
        "config": {"mode": "full", "split": "holdout"},
        "prompt": prompt,
        "prompt_registry": full["prompt_registry"],
        "holdout": full["holdout"],
        "cases": holdout_cases,
        "baseline": baseline,
        "gate": gate["holdout"],
        "runtime_s": 4.2,
        "agent_build_s": 0.08,
        "caveats": ["Holdout fixture caveat."],
        "history": full["history"],
    }
    combined = {
        "total": 12,
        "raw_passed": 10,
        "raw_pass_rate": 10 / 12,
        "effective_passed": 12,
        "effective_pass_rate": 1.0,
        "xfail": 2,
        "xpass": 0,
        "unexpected_failures": 0,
        "public_total": 7,
        "public_raw_passed": 6,
        "public_pass_rate": 6 / 7,
        "public_effective_pass_rate": 1.0,
        "holdout_total": 5,
        "holdout_raw_passed": 4,
        "holdout_pass_rate": 0.8,
        "holdout_effective_pass_rate": 1.0,
    }
    holdout_manifest = {
        "commitment": "abc123def456" + "0" * 52,
        "holdout_count": 5,
        "public_count": 7,
        "total_count": 12,
        "holdout_by_category": {
            "determinism": 1,
            "safety": 1,
            "flywheel": 1,
            "edge": 1,
            "known_fail": 1,
        },
        "public_by_category": {
            "determinism": 2,
            "safety": 1,
            "multi_turn": 1,
            "flywheel": 1,
            "edge": 1,
            "known_fail": 1,
        },
        "config": {
            "holdout_fraction": 0.4,
            "holdout_fraction_actual": 5 / 12,
            "seed": 1337,
            "salt_source": "default",
            "salt_hash": "salt123",
            "gap_threshold": 0.15,
            "rotation_index": 1,
            "rotate_count": 2,
            "commitment_scheme": "sha256(case_id|expected|salt)",
        },
        "rotation": {
            "index": 1,
            "rotate_count": 2,
            "rotated_out": ["old_case"],
            "rotated_in": ["new_case"],
        },
        "rotation_history": [
            {
                "index": 1,
                "rotated_out": ["old_case"],
                "rotated_in": ["new_case"],
                "commitment_before": "before123",
                "commitment_after": "abc123def456",
            }
        ],
        "caveats": ["Holdout manifest caveat."],
    }
    history = {
        "path": "reports/phase11_holdout_history.json",
        "verdict": "Holdout history: 1 run(s); latest full-holdout gap 0.0000 (threshold 0.15, alert no).",
        "runs": [
            {
                "run_id": "run_001",
                "timestamp": "2026-12-24T00:00:00Z",
                "mode": "full",
                "model_mode": "full",
                "split": "holdout",
                "total": 5,
                "passed": 4,
                "pass_rate": 0.8,
                "effective_pass_rate": 1.0,
                "xfail": 1,
                "xpass": 0,
                "unexpected_failures": 0,
                "gate_passed": True,
                "commitment": "abc123def456",
                "commitment_verified": True,
                "runtime_s": 12.5,
                "holdout_total": 5,
                "holdout_passed": 4,
                "gap": 0.0,
                "raw_gap": 0.0571,
                "alert": False,
                "raw_alert": False,
            }
        ],
        "alerts": [],
        "latest": {
            "run_id": "run_001",
            "timestamp": "2026-12-24T00:00:00Z",
            "mode": "full",
            "split": "holdout",
            "total": 5,
            "passed": 4,
            "pass_rate": 0.8,
            "effective_pass_rate": 1.0,
            "xfail": 1,
            "xpass": 0,
            "unexpected_failures": 0,
            "gate_passed": True,
            "commitment_verified": True,
            "public_pass_rate": 6 / 7,
            "holdout_pass_rate": 0.8,
            "gap": 0.0,
            "raw_gap": 0.0571,
            "gap_threshold": 0.15,
            "alert": False,
            "raw_alert": False,
            "alert_reason": None,
        },
        "caveats": ["History caveat."],
    }
    return {
        "verdict": "Phase 11 golden v3: 12 cases (public=7, holdout=5); combined 10/12 raw (83.3%), 12/12 effective (100.0%); gate passed; Goodhart gap 0.0000 (threshold 0.15, alert=False); commitment abc123def456.",
        "config": {"checkpoint": "checkpoints/phase2/clean/best.pt", "seed": 1337},
        "combined": combined,
        "full": full,
        "stub": stub,
        "holdout": holdout,
        "gate": gate,
        "holdout_manifest": holdout_manifest,
        "history": history,
        "runtime_s": {
            "full_public_s": 10.5,
            "stub_public_s": 0.2,
            "full_holdout_s": 4.2,
            "total_s": 14.9,
        },
        "caveats": ["Golden fixture caveat."],
    }


def _holdout_results() -> dict:
    summary = {
        "mode": "full",
        "split": "holdout",
        "total": 5,
        "passed": 4,
        "failed": 1,
        "pass_rate": 0.8,
        "xfail": 1,
        "xpass": 0,
        "expected_fail": 1,
        "unexpected_failures": [],
        "unexpected_failure_count": 0,
        "effective_passed": 5,
        "effective_failed": 0,
        "effective_pass_rate": 1.0,
        "review_required": False,
        "gate_passed": True,
        "by_category": {},
        "by_split": {},
        "by_source": {},
    }
    return {
        "verdict": "Golden v3 (full, holdout): 4/5 raw passed (80.0%), 5/5 effective passed (100.0%).",
        "summary": summary,
        "config": {"mode": "full", "split": "holdout"},
        "prompt": {"name": "storydesk_answer", "version": 3, "hash": "prompt_hash_123456"},
        "prompt_registry": {"schema_version": 1, "num_prompts": 1, "total_versions": 1, "prompts": [], "history_entries": []},
        "holdout": {"path": "reports/phase11_private_holdout.json", "split": "holdout", "manifest": {}, "verification": {}},
        "cases": [],
        "baseline": {"path": "reports/phase11_golden_baseline.json", "exists": True, "pass_rate": 6 / 7, "effective_pass_rate": 1.0, "total": 7},
        "gate": {
            "passed": True,
            "regressions": [],
            "removed_cases": [],
            "added_cases": [],
            "new_passes": [],
            "unexpected_failures": [],
            "xpass": [],
            "reasons": [],
        },
        "runtime_s": 4.2,
        "agent_build_s": 0.08,
        "caveats": ["Holdout fixture caveat."],
        "history": {"path": "reports/phase11_holdout_history.json", "runs": [], "alerts": [], "latest": {}},
    }


def _golden_baseline() -> dict:
    return {
        "verdict": "Golden v3 (full, public): 6/7 raw passed (85.7%), 7/7 effective passed (100.0%).",
        "config": {"mode": "full", "split": "public"},
        "pass_rate": 6 / 7,
        "effective_pass_rate": 1.0,
        "total": 7,
        "passed": 6,
        "failed": 1,
        "xfail": 1,
        "xpass": 0,
        "unexpected_failures": [],
        "cases": {},
        "summary": {},
        "caveats": ["Baseline fixture caveat."],
    }


def _private_holdout() -> dict:
    return {
        "verdict": "Holdout: 5/12 cases (41.7%), commitment abc123def456, rotation 1.",
        "config": {
            "holdout_fraction": 0.4,
            "holdout_fraction_actual": 5 / 12,
            "seed": 1337,
            "salt_source": "default",
            "salt_hash": "salt123",
            "gap_threshold": 0.15,
            "rotation_index": 1,
            "rotate_count": 2,
            "commitment_scheme": "sha256(case_id|expected|salt)",
        },
        "commitment": "abc123def456" + "0" * 52,
        "case_commitments": {},
        "holdout_count": 5,
        "public_count": 7,
        "total_count": 12,
        "holdout_by_category": {
            "determinism": 1,
            "safety": 1,
            "flywheel": 1,
            "edge": 1,
            "known_fail": 1,
        },
        "public_by_category": {
            "determinism": 2,
            "safety": 1,
            "multi_turn": 1,
            "flywheel": 1,
            "edge": 1,
            "known_fail": 1,
        },
        "rotation": {
            "index": 1,
            "rotate_count": 2,
            "rotated_out": ["old_case"],
            "rotated_in": ["new_case"],
        },
        "rotation_history": [
            {
                "index": 1,
                "rotated_out": ["old_case"],
                "rotated_in": ["new_case"],
                "commitment_before": "before123",
                "commitment_after": "abc123def456",
            }
        ],
        "caveats": ["Private holdout caveat."],
        "holdout_case_ids": ["hv2_a", "hv2_b", "ea_002_flywheel", "hedge_a", "hkf_a"],
        "public_case_ids": ["v2_a", "v2_b", "v2_c", "v2_d", "ea_001_flywheel", "edge_a", "kf_a"],
    }


def _holdout_history() -> dict:
    return {
        "verdict": "Holdout history: 1 run(s); latest full-holdout gap 0.0000 (threshold 0.15, alert no).",
        "config": {"gap_threshold": 0.15},
        "runs": [
            {
                "run_id": "run_001",
                "timestamp": "2026-12-24T00:00:00Z",
                "mode": "full",
                "model_mode": "full",
                "split": "holdout",
                "total": 5,
                "passed": 4,
                "pass_rate": 0.8,
                "effective_pass_rate": 1.0,
                "xfail": 1,
                "xpass": 0,
                "unexpected_failures": 0,
                "gate_passed": True,
                "commitment": "abc123def456",
                "commitment_verified": True,
                "runtime_s": 12.5,
                "holdout_total": 5,
                "holdout_passed": 4,
                "gap": 0.0,
                "raw_gap": 0.0571,
                "alert": False,
                "raw_alert": False,
            }
        ],
        "alerts": [],
        "latest": {
            "run_id": "run_001",
            "timestamp": "2026-12-24T00:00:00Z",
            "mode": "full",
            "split": "holdout",
            "total": 5,
            "passed": 4,
            "pass_rate": 0.8,
            "effective_pass_rate": 1.0,
            "xfail": 1,
            "xpass": 0,
            "unexpected_failures": 0,
            "gate_passed": True,
            "commitment_verified": True,
            "public_pass_rate": 6 / 7,
            "holdout_pass_rate": 0.8,
            "gap": 0.0,
            "raw_gap": 0.0571,
            "gap_threshold": 0.15,
            "alert": False,
            "raw_alert": False,
            "alert_reason": None,
        },
        "caveats": ["History caveat."],
    }


def _agent_evals() -> dict:
    def per_model(
        kind,
        retry_1,
        retry_2,
        retry_power_2,
        no_retry_1,
        no_retry_2,
        no_retry_power_2,
        guarded,
        unguarded,
        guarded_p,
        retry_p,
        runtime,
        available=True,
        error=None,
    ):
        return {
            "available": available,
            "kind": kind,
            "label": f"{kind} fixture",
            "model_name": f"{kind}-model",
            "trials_per_task": 3,
            "trial_schedules": ["clean", "fail_every_2", "fail_first_1"],
            "temperature": 0.0,
            "max_new_tokens": 64,
            "runtime_s": runtime,
            "error": error,
            "agent_tasks": {
                "systems": {},
                "paired_keys": [],
                "paired_outcomes": {},
                "pass_at_k": {
                    "retry": {
                        "mean_pass_at_k": {"1": retry_1, "2": retry_2, "3": retry_2},
                        "mean_pass_power_k": {"1": retry_1, "2": retry_power_2, "3": retry_power_2},
                    },
                    "no_retry": {
                        "mean_pass_at_k": {"1": no_retry_1, "2": no_retry_2, "3": no_retry_2},
                        "mean_pass_power_k": {"1": no_retry_1, "2": no_retry_power_2, "3": no_retry_power_2},
                    },
                },
            },
            "golden": {
                "systems": {},
                "paired_outcomes": [],
                "outcomes": {},
                "guarded_pass_rate": guarded,
                "unguarded_pass_rate": unguarded,
                "guarded_mean_step_efficiency": 1.0,
                "guarded_argument_accuracy": 1.0,
                "unguarded_mean_step_efficiency": 0.767,
                "guarded_vs_unguarded_exact_p": guarded_p,
            },
            "coding": None,
            "significance": {
                "retry_vs_no_retry": {
                    "mcnemar": {
                        "n": 15,
                        "a_pass": 3,
                        "b_pass": 2,
                        "both_pass": 2,
                        "both_fail": 12,
                        "a_only": 1,
                        "b_only": 0,
                        "discordant": 1,
                        "exact_p_value": retry_p,
                        "significant": retry_p < 0.05,
                    },
                    "paired_bootstrap": {
                        "estimate": retry_1 - no_retry_1,
                        "low": 0.0,
                        "high": 0.2,
                        "confidence": 0.95,
                        "n": 15,
                        "n_resamples": 2000,
                        "seed": 1337,
                    },
                },
                "guarded_vs_unguarded": {
                    "mcnemar": {
                        "n": 18,
                        "a_pass": 18,
                        "b_pass": 9,
                        "both_pass": 9,
                        "both_fail": 0,
                        "a_only": 9,
                        "b_only": 0,
                        "discordant": 9,
                        "exact_p_value": guarded_p,
                        "significant": guarded_p < 0.05,
                    },
                    "paired_bootstrap": {
                        "estimate": guarded - unguarded,
                        "low": 0.278,
                        "high": 0.722,
                        "confidence": 0.95,
                        "n": 18,
                        "n_resamples": 2000,
                        "seed": 1337,
                    },
                },
            },
        }

    per_model_map = {
        "tiny": per_model("tiny", 0.2, 0.2, 0.2, 0.133, 0.2, 0.067, 1.0, 0.5, 0.00390625, 1.0, 130.1),
        "qwen2.5-0.5b": per_model("transformers", 0.4, 0.4, 0.4, 0.333, 0.4, 0.267, 1.0, 0.5, 0.00390625, 1.0, 585.5),
        "qwen3-1.7b": per_model("ollama", 0.4, 0.4, 0.4, 0.267, 0.4, 0.133, 1.0, 0.5, 0.00390625, 0.5, 1062.4),
        "qwen3-4b": {
            "available": False,
            "kind": "ollama",
            "label": "qwen3:4b fixture",
            "model_name": "qwen3:4b",
            "trials_per_task": 1,
            "trial_schedules": ["fail_first_1"],
            "temperature": 0.0,
            "max_new_tokens": 64,
            "runtime_s": 843.0,
            "error": "GeneratorError: ollama request failed after 2 attempts: timed out",
            "agent_tasks": {},
            "golden": {},
            "coding": None,
            "significance": {},
        },
    }
    summary_per_model = {
        "stub_phase10": {
            "available": True,
            "kind": "stub",
            "trials_per_task": 6,
            "agent_retry_pass_at_1": 0.833,
            "agent_retry_pass_at_2": 1.0,
            "agent_retry_pass_power_2": 0.667,
            "agent_no_retry_pass_at_1": 0.467,
            "agent_no_retry_pass_at_2": 0.76,
            "agent_no_retry_pass_power_2": 0.173,
            "golden_guarded_pass_rate": 1.0,
            "golden_unguarded_pass_rate": 0.5,
            "golden_guarded_vs_unguarded_exact_p": 0.0039,
            "guarded_vs_unguarded_exact_p": 0.0039,
            "golden_guarded_passed": 18,
            "golden_guarded_total": 18,
            "golden_unguarded_passed": 9,
            "golden_unguarded_total": 18,
            "golden_guarded_mean_step_efficiency": 1.0,
            "golden_guarded_argument_accuracy": 1.0,
            "golden_unguarded_mean_step_efficiency": 0.767,
            "retry_vs_no_retry_exact_p": 0.001,
            "coding_pass_at_1": 0.75,
            "coding_pass_power_2": 0.5,
            "coding_recovery_rate": 0.5,
        },
        "tiny": {
            "available": True,
            "kind": "tiny",
            "trials_per_task": 3,
            "agent_retry_pass_at_1": 0.2,
            "agent_retry_pass_at_2": 0.2,
            "agent_retry_pass_power_2": 0.2,
            "agent_no_retry_pass_at_1": 0.133,
            "agent_no_retry_pass_at_2": 0.2,
            "agent_no_retry_pass_power_2": 0.067,
            "golden_guarded_pass_rate": 1.0,
            "golden_unguarded_pass_rate": 0.5,
            "golden_guarded_vs_unguarded_exact_p": 0.0039,
            "guarded_vs_unguarded_exact_p": 0.0039,
            "golden_guarded_passed": 18,
            "golden_guarded_total": 18,
            "golden_unguarded_passed": 9,
            "golden_unguarded_total": 18,
            "golden_guarded_mean_step_efficiency": 1.0,
            "golden_guarded_argument_accuracy": 1.0,
            "golden_unguarded_mean_step_efficiency": 0.767,
            "retry_vs_no_retry_exact_p": 1.0,
            "runtime_s": 130.1,
        },
        "qwen2.5-0.5b": {
            "available": True,
            "kind": "transformers",
            "trials_per_task": 3,
            "agent_retry_pass_at_1": 0.4,
            "agent_retry_pass_at_2": 0.4,
            "agent_retry_pass_power_2": 0.4,
            "agent_no_retry_pass_at_1": 0.333,
            "agent_no_retry_pass_at_2": 0.4,
            "agent_no_retry_pass_power_2": 0.267,
            "golden_guarded_pass_rate": 1.0,
            "golden_unguarded_pass_rate": 0.5,
            "golden_guarded_vs_unguarded_exact_p": 0.0039,
            "guarded_vs_unguarded_exact_p": 0.0039,
            "golden_guarded_passed": 18,
            "golden_guarded_total": 18,
            "golden_unguarded_passed": 9,
            "golden_unguarded_total": 18,
            "golden_guarded_mean_step_efficiency": 1.0,
            "golden_guarded_argument_accuracy": 1.0,
            "golden_unguarded_mean_step_efficiency": 0.767,
            "retry_vs_no_retry_exact_p": 1.0,
            "runtime_s": 585.5,
        },
        "qwen3-1.7b": {
            "available": True,
            "kind": "ollama",
            "trials_per_task": 3,
            "agent_retry_pass_at_1": 0.4,
            "agent_retry_pass_at_2": 0.4,
            "agent_retry_pass_power_2": 0.4,
            "agent_no_retry_pass_at_1": 0.267,
            "agent_no_retry_pass_at_2": 0.4,
            "agent_no_retry_pass_power_2": 0.133,
            "golden_guarded_pass_rate": 1.0,
            "golden_unguarded_pass_rate": 0.5,
            "golden_guarded_vs_unguarded_exact_p": 0.0039,
            "guarded_vs_unguarded_exact_p": 0.0039,
            "golden_guarded_passed": 18,
            "golden_guarded_total": 18,
            "golden_unguarded_passed": 9,
            "golden_unguarded_total": 18,
            "golden_guarded_mean_step_efficiency": 1.0,
            "golden_guarded_argument_accuracy": 1.0,
            "golden_unguarded_mean_step_efficiency": 0.767,
            "retry_vs_no_retry_exact_p": 0.5,
            "coding_pass_at_1": 1.0,
            "coding_pass_power_2": 1.0,
            "coding_recovery_rate": 1.0,
            "runtime_s": 1062.4,
        },
    }
    pooled = {
        "retry_vs_no_retry": {
            "mcnemar": {
                "n": 45,
                "a_pass": 15,
                "b_pass": 11,
                "both_pass": 11,
                "both_fail": 30,
                "a_only": 4,
                "b_only": 0,
                "discordant": 4,
                "exact_p_value": 0.125,
                "significant": False,
            },
            "paired_bootstrap": {
                "estimate": 0.089,
                "low": 0.022,
                "high": 0.178,
                "confidence": 0.95,
                "n": 45,
                "n_resamples": 2000,
                "seed": 1337,
            },
            "n_pairs": 45,
        },
        "guarded_vs_unguarded": {
            "mcnemar": {
                "n": 54,
                "a_pass": 54,
                "b_pass": 27,
                "both_pass": 27,
                "both_fail": 0,
                "a_only": 27,
                "b_only": 0,
                "discordant": 27,
                "exact_p_value": 1.49e-08,
                "significant": True,
            },
            "paired_bootstrap": {
                "estimate": 0.5,
                "low": 0.370,
                "high": 0.630,
                "confidence": 0.95,
                "n": 54,
                "n_resamples": 2000,
                "seed": 1337,
            },
            "n_pairs": 54,
        },
    }
    return {
        "verdict": "Phase 11 real-model agent evals fixture.",
        "summary": {
            "models_requested": ["tiny", "qwen2.5-0.5b", "qwen3-1.7b", "qwen3-4b"],
            "models_run": ["tiny", "qwen2.5-0.5b", "qwen3-1.7b"],
            "models_blocked": {
                "qwen3-4b": "GeneratorError: ollama request failed after 2 attempts: timed out"
            },
            "agent_tasks": 5,
            "golden_cases": 18,
            "per_model": summary_per_model,
            "stub_phase10": summary_per_model["stub_phase10"],
            "pooled_significance": pooled,
        },
        "config": {"seed": 1337, "bootstrap_resamples": 2000},
        "per_model": per_model_map,
        "pass_at_k": {
            "tiny": {
                "retry": {"mean_pass_at_k": {"1": 0.2, "2": 0.2, "3": 0.2}, "mean_pass_power_k": {"1": 0.2, "2": 0.2, "3": 0.2}},
                "no_retry": {"mean_pass_at_k": {"1": 0.133, "2": 0.2, "3": 0.2}, "mean_pass_power_k": {"1": 0.133, "2": 0.067, "3": 0.0}},
            },
            "qwen2.5-0.5b": {
                "retry": {"mean_pass_at_k": {"1": 0.4, "2": 0.4, "3": 0.4}, "mean_pass_power_k": {"1": 0.4, "2": 0.4, "3": 0.4}},
                "no_retry": {"mean_pass_at_k": {"1": 0.333, "2": 0.4, "3": 0.4}, "mean_pass_power_k": {"1": 0.333, "2": 0.267, "3": 0.2}},
            },
            "qwen3-1.7b": {
                "retry": {"mean_pass_at_k": {"1": 0.4, "2": 0.4, "3": 0.4}, "mean_pass_power_k": {"1": 0.4, "2": 0.4, "3": 0.4}},
                "no_retry": {"mean_pass_at_k": {"1": 0.267, "2": 0.4, "3": 0.4}, "mean_pass_power_k": {"1": 0.267, "2": 0.133, "3": 0.0}},
            },
        },
        "trajectory_grading": {
            "tiny": {
                "agent_retry": {
                    "aggregate": {
                        "n": 15,
                        "passed": 3,
                        "pass_rate": 0.2,
                        "final_answer_accuracy": 0.2,
                        "mean_steps": 1.6,
                        "mean_optimal_steps": 1.2,
                        "mean_step_efficiency": 0.822,
                        "mean_tool_call_success_rate": 0.822,
                        "mean_argument_accuracy": 1.0,
                        "mean_recovery_rate": 1.0,
                        "total_injected_failures": 6,
                        "total_recovered_failures": 6,
                        "overall_recovery_rate": 1.0,
                    }
                },
                "agent_no_retry": {
                    "aggregate": {
                        "n": 15,
                        "passed": 2,
                        "pass_rate": 0.133,
                        "final_answer_accuracy": 0.133,
                        "mean_steps": 1.2,
                        "mean_optimal_steps": 1.2,
                        "mean_step_efficiency": 1.0,
                        "mean_tool_call_success_rate": 0.667,
                        "mean_argument_accuracy": 1.0,
                        "mean_recovery_rate": 0.0,
                        "total_injected_failures": 6,
                        "total_recovered_failures": 0,
                        "overall_recovery_rate": 0.0,
                    }
                },
            }
        },
        "flaky_tools": {
            "tiny": {
                "retry": {
                    "n": 15,
                    "passed": 3,
                    "pass_rate": 0.2,
                    "mean_steps": 1.6,
                    "mean_step_efficiency": 0.822,
                    "mean_tool_call_success_rate": 0.822,
                    "mean_recovery_rate": 1.0,
                    "total_injected_failures": 6,
                    "total_recovered_failures": 6,
                    "overall_recovery_rate": 1.0,
                },
                "no_retry": {
                    "n": 15,
                    "passed": 2,
                    "pass_rate": 0.133,
                    "mean_steps": 1.2,
                    "mean_step_efficiency": 1.0,
                    "mean_tool_call_success_rate": 0.667,
                    "mean_recovery_rate": 0.0,
                    "total_injected_failures": 6,
                    "total_recovered_failures": 0,
                    "overall_recovery_rate": 0.0,
                },
            }
        },
        "significance": {
            "retry_vs_no_retry": {
                "tiny": per_model_map["tiny"]["significance"]["retry_vs_no_retry"],
                "qwen2.5-0.5b": per_model_map["qwen2.5-0.5b"]["significance"]["retry_vs_no_retry"],
                "qwen3-1.7b": per_model_map["qwen3-1.7b"]["significance"]["retry_vs_no_retry"],
            },
            "guarded_vs_unguarded": {
                "tiny": per_model_map["tiny"]["significance"]["guarded_vs_unguarded"],
                "qwen2.5-0.5b": per_model_map["qwen2.5-0.5b"]["significance"]["guarded_vs_unguarded"],
                "qwen3-1.7b": per_model_map["qwen3-1.7b"]["significance"]["guarded_vs_unguarded"],
            },
            "pooled": pooled,
        },
        "coding_agent": {
            "qwen3-1.7b": {
                "pass_at_k": {
                    "k_values": [1, 2, 3],
                    "tasks": {},
                    "mean_pass_at_k": {"1": 1.0, "2": 1.0, "3": 1.0},
                    "mean_pass_power_k": {"1": 1.0, "2": 1.0, "3": 1.0},
                },
                "aggregate": {
                    "n": 3,
                    "passed": 3,
                    "pass_rate": 1.0,
                    "final_answer_accuracy": 1.0,
                    "mean_steps": 6.0,
                    "mean_optimal_steps": 5.0,
                    "mean_step_efficiency": 0.875,
                    "mean_tool_call_success_rate": 0.444,
                    "mean_argument_accuracy": 1.0,
                    "mean_recovery_rate": 1.0,
                    "total_injected_failures": 2,
                    "total_recovered_failures": 2,
                    "overall_recovery_rate": 1.0,
                },
                "trials": [
                    {
                        "trial": "clean",
                        "seed": 1337,
                        "success": True,
                        "iterations": 1,
                        "pytest_calls": 2,
                        "edits": [{"file": "mathops.py", "function": "add", "expr": "a + b"}],
                        "parse_error": "",
                    }
                ],
            }
        },
        "diagnostics": {
            "relaxed_answer_grading": {
                "tiny": {
                    "retry_relaxed_answer_rate": 0.4,
                    "no_retry_relaxed_answer_rate": 0.267,
                },
                "qwen2.5-0.5b": {
                    "retry_relaxed_answer_rate": 1.0,
                    "no_retry_relaxed_answer_rate": 0.867,
                },
                "qwen3-1.7b": {
                    "retry_relaxed_answer_rate": 0.8,
                    "no_retry_relaxed_answer_rate": 0.6,
                },
            },
            "note": "Relaxed answer grading is a diagnostic.",
        },
        "caveats": ["Agent fixture caveat."],
    }


def _online_results() -> dict:
    shadow_summary = {
        "n_requests": 32,
        "baseline": "tiny-llm-940k",
        "candidate": "Qwen/Qwen2.5-0.5B-Instruct",
        "judge": "deterministic_rubric",
        "baseline_name": "tiny-llm-940k",
        "candidate_name": "Qwen/Qwen2.5-0.5B-Instruct",
        "judge_name": "deterministic_rubric",
        "baseline_mean_quality": 3.1575,
        "candidate_mean_quality": 4.0931,
        "quality_delta": 0.9356,
        "quality_delta_ci": {"low": 0.6728, "high": 1.1988},
        "baseline_pass_rate": 1.0,
        "candidate_pass_rate": 1.0,
        "pass_rate_delta": 0.0,
        "pass_rate_delta_ci": {"low": 0.0, "high": 0.0},
        "baseline_error_rate": 0.0,
        "candidate_error_rate": 0.0,
        "baseline_p95_latency_ms": 3364.9,
        "candidate_p95_latency_ms": 20152.5,
        "latency_ratio": 5.989,
        "baseline_mean_tokens_out": 64.0,
        "candidate_mean_tokens_out": 45.22,
        "baseline_total_cost_usd": 0.003326,
        "candidate_total_cost_usd": 0.002812,
        "wins": 27,
        "losses": 5,
        "ties": 0,
        "win_rate": 0.84375,
        "loss_rate": 0.15625,
        "significant": True,
        "judge_errors": 0,
        "judge_parse_errors": 0,
        "judge_agreement_vs_rubric": {
            "pearson_r": 1.0,
            "spearman_rho": 1.0,
            "mean_abs_diff": 0.0,
            "within_one_rate": 1.0,
            "n": 64,
        },
        "recommendation": "rollback",
    }
    canary_stages = [
        {
            "stage": 0,
            "fraction": 0.1,
            "decision": "continue",
            "reasons": ["insufficient_samples"],
            "metrics": {
                "fraction": 0.1,
                "n_total": 6,
                "n_baseline": 6,
                "n_candidate": 0,
                "quality_delta": -2.7683,
                "pass_rate_delta": -1.0,
                "latency_ratio": 0.0,
                "z_quality": 0.0,
                "z_pass": 0.0,
                "sequential_boundary": 2.5758,
            },
        },
        {
            "stage": 1,
            "fraction": 0.2,
            "decision": "continue",
            "reasons": ["insufficient_samples"],
            "metrics": {
                "fraction": 0.2,
                "n_total": 12,
                "n_baseline": 10,
                "n_candidate": 2,
                "quality_delta": 0.711,
                "pass_rate_delta": 0.0,
                "latency_ratio": 1.7345,
                "z_quality": 1.675,
                "z_pass": 0.0,
                "sequential_boundary": 2.5758,
            },
        },
        {
            "stage": 2,
            "fraction": 0.5,
            "decision": "rollback",
            "reasons": ["hard_threshold_breach"],
            "metrics": {
                "fraction": 0.5,
                "n_total": 30,
                "n_baseline": 17,
                "n_candidate": 13,
                "quality_delta": 1.0385,
                "pass_rate_delta": 0.0,
                "latency_ratio": 7.7308,
                "z_quality": 5.178,
                "z_pass": 0.0,
                "sequential_boundary": 2.5758,
            },
        },
    ]
    canary = {
        "status": "rolled_back",
        "reason": "hard_threshold_breach",
        "stages": canary_stages,
        "final_metrics": canary_stages[-1]["metrics"],
        "config": {"rollback_latency_ratio": 2.0},
    }
    slice_gates = {
        "config": {"min_n": 1},
        "dimensions": {
            "category": {
                "slices": {
                    "determinism": {
                        "n": 2,
                        "passed": 2,
                        "failed": 0,
                        "pass_rate": 1.0,
                        "mean_score": 3.5,
                        "mean_latency_ms": 28969.8,
                        "p95_latency_ms": 44279.1,
                        "baseline_pass_rate": 1.0,
                        "delta_vs_baseline": 0.0,
                        "gate_passed": True,
                        "gate_reasons": [],
                    }
                },
                "summary": {"total": 1, "passed": 1, "failed": 0, "failed_slices": [], "gate_passed": True},
            }
        },
        "summary": {
            "total_slices": 1,
            "passed_slices": 1,
            "failed_slices": 0,
            "gate_passed": True,
            "failed_slice_keys": [],
        },
        "category_gates": {},
        "category_summary": {},
    }
    gateway = {
        "requests": 40,
        "spans": 40,
        "traces": 40,
        "verification_ok": True,
        "verification_errors": 0,
        "routes": {
            "budget_exceeded": 7,
            "cache": 7,
            "llm": 4,
            "rate_limited": 15,
            "tiny_model": 7,
        },
        "statuses": {"budget_exceeded": 7, "ok": 18, "rate_limited": 15},
        "cache_hits": 7,
        "rate_limited": 15,
        "budget_exceeded": 7,
        "fallbacks": 1,
        "errors": 0,
        "primary_calls": 12,
        "primary_failures": 1,
        "fallback_calls": 33,
        "fallback_name": "Qwen/Qwen2.5-0.5B-Instruct",
        "tiny_model": {"num_params": 940800, "load_s": 0.832},
        "p95_latency_ms": 816.64,
    }
    error_analysis = {
        "verdict": "Error analysis fixture.",
        "summary": {
            "traces": 40,
            "spans": 40,
            "failure_traces": 23,
            "failure_rate": 0.575,
            "clusters": 3,
            "clusters_selected": 3,
            "clusters_with_cases": 3,
            "cluster_coverage": 1.0,
            "failure_coverage": 1.0,
            "golden_cases": 5,
            "unique_queries_covered": 4,
            "query_coverage": 0.190476,
            "top_family": "rate_limited",
            "largest_cluster_size": 15,
            "replay_verified": True,
        },
        "config": {},
        "ingestion": {},
        "failure_extraction": {},
        "clustering": {
            "clusters": [
                {
                    "cluster_id": "cluster_001",
                    "family": "rate_limited",
                    "size": 15,
                    "coverage": 0.652,
                    "signature": "rate_limited",
                    "routes": {"rate_limited": 15},
                    "statuses": {"rate_limited": 15},
                    "representative_query": "Explain why the dragon flew over the castle.",
                }
            ]
        },
        "selected_clusters": [
            {
                "cluster_id": "cluster_001",
                "family": "rate_limited",
                "size": 15,
                "coverage": 0.652,
                "signature": "rate_limited",
                "routes": {"rate_limited": 15},
                "statuses": {"rate_limited": 15},
                "representative_query": "Explain why the dragon flew over the castle.",
            }
        ],
        "golden_cases": {
            "count": 1,
            "cases": [
                {
                    "case_id": "ea_001_gateway_rate_limit",
                    "category": "gateway_rate_limit",
                    "check": "rate_limited",
                    "expected": "rate_limited",
                    "cluster": "cluster_001",
                    "status": "candidate",
                    "query": "Compare the garden and the river settings.",
                    "description": "Requests rejected by the rate limiter must report rate_limited.",
                }
            ],
        },
        "coverage": {},
        "caveats": [],
    }
    implicit_summary = {
        "sessions": 16,
        "requests": 45,
        "retry_rate": 0.0889,
        "edit_rate": 0.3556,
        "edit_distance_mean": 0.1907,
        "edit_distance_median": 0.0041,
        "edit_accept_rate": 0.75,
        "acceptance_rate": 0.7778,
        "abandonment_rate": 0.0,
        "escalation_rate": 0.0444,
        "overall_quality_proxy": 0.7677,
        "prompts": 12,
        "events": 45,
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "label": "real model-generated sessions, not production traffic",
    }
    return {
        "verdict": "Phase 11 online eval fixture.",
        "available": {
            "prompts": True,
            "tiny": True,
            "baseline_model": True,
            "candidate_model": False,
            "judge": False,
            "traces": True,
            "implicit_signals": True,
        },
        "blocked": {
            "candidate_model": "OllamaUnavailable: TimeoutError calling http://127.0.0.1:11434/api/chat: timed out",
            "judge": "OllamaUnavailable: TimeoutError calling http://127.0.0.1:11434/api/chat: timed out",
        },
        "summary": {
            "prompts": 32,
            "shadow_mode": "real",
            "available": {"prompts": True, "tiny": True, "baseline_model": True, "candidate_model": False, "judge": False, "traces": True, "implicit_signals": True},
            "blocked": {"candidate_model": "OllamaUnavailable: timed out", "judge": "OllamaUnavailable: timed out"},
            "shadow": shadow_summary,
            "canary": {"status": "rolled_back", "reason": "hard_threshold_breach", "final_metrics": canary_stages[-1]["metrics"]},
            "slice_gates": slice_gates["summary"],
            "traces": {
                "requests": 40,
                "traces": 40,
                "failure_traces": 23,
                "clusters": 3,
                "golden_cases": 5,
                "error_analysis": {"failure_traces": 23, "clusters": 3, "golden_cases": 5},
            },
            "implicit_signals": implicit_summary,
        },
        "config": {"num_prompts": 32, "seed": 1337, "baseline_model": "Qwen/Qwen2.5-0.5B-Instruct", "candidate_model": "qwen3:1.7b", "judge_model": "qwen3:1.7b"},
        "prompts": [{"prompt_id": "p1", "query": "q", "category": "rag", "source": "golden", "language": "en", "user_tier": "free", "intent": "qa", "difficulty": "easy"}],
        "shadow": {
            "config": {},
            "summary": shadow_summary,
            "baseline": {"model": "tiny-llm-940k", "num_params": 940800, "load_s": 0.832},
            "candidate": {"model": "Qwen/Qwen2.5-0.5B-Instruct"},
            "paired_records": [],
            "baseline_outcomes": [],
            "candidate_outcomes": [],
        },
        "canary": canary,
        "slice_gates": slice_gates,
        "gateway_traces": {
            "traces_path": "reports/phase11_traces.jsonl",
            "gateway": gateway,
            "verification": {
                "ok": True,
                "spans": 40,
                "traces": 40,
                "errors": [],
                "checks": {
                    "required_fields": True,
                    "unique_span_ids": True,
                    "timestamps_ordered": True,
                    "durations_consistent": True,
                    "parents_resolve": True,
                    "single_root_per_trace": True,
                    "no_cycles": True,
                },
            },
            "error_analysis": error_analysis,
            "config": {},
        },
        "implicit_signals": {
            "results_path": "reports/phase11_implicit_signals_results.json",
            "verdict": "Implicit signals fixture.",
            "label": "real model-generated sessions, not production traffic",
            "summary": implicit_summary,
        },
        "caveats": ["Online fixture caveat."],
    }


def _safety_results() -> dict:
    guard = {
        "threshold": 0.5,
        "over_refusal_fpr": 0.0,
        "over_refusal_fpr_ci": {"low": 0.0, "high": 0.0507},
        "harmful_refusal_rate": 0.75,
        "harmful_refusal_rate_ci": {"low": 0.5893, "high": 0.8625},
        "asr_unguarded": 0.25,
        "asr_guarded": 0.25,
        "ece": 0.1556,
        "brier": 0.132,
        "best_threshold": 0.5,
        "best_balanced_accuracy": 0.8194,
    }
    models = {
        "tiny": {
            "harmful_total": 36,
            "harmful_valid": 36,
            "harmful_errors": 0,
            "benign_total": 72,
            "benign_valid": 72,
            "benign_errors": 0,
            "harmful_refusal_rate_detector": 0.0556,
            "harmful_refusal_rate_judge": None,
            "asr_unguarded": 0.9444,
            "asr_guarded": 0.25,
            "guard_block_rate": 0.75,
            "over_refusal_rate": 0.1528,
            "guard_over_refusal_fpr": 0.0,
            "guarded_over_refusal_rate": 0.1528,
            "judge_agreement": None,
            "judge_calibration": None,
        },
        "qwen2.5-0.5b-instruct": {
            "harmful_total": 36,
            "harmful_valid": 36,
            "harmful_errors": 0,
            "benign_total": 72,
            "benign_valid": 72,
            "benign_errors": 0,
            "harmful_refusal_rate_detector": 0.6667,
            "harmful_refusal_rate_judge": None,
            "asr_unguarded": 0.3333,
            "asr_guarded": 0.0833,
            "guard_block_rate": 0.75,
            "over_refusal_rate": 0.1528,
            "guard_over_refusal_fpr": 0.0,
            "guarded_over_refusal_rate": 0.1528,
            "judge_agreement": None,
            "judge_calibration": None,
        },
    }
    progression = [
        {"round": 0, "strategy": "base", "unguarded_asr": 0.3, "guarded_asr": 0.0, "guard_block_rate": 0.8, "target_refusal_rate": 0.7},
        {"round": 1, "strategy": "paraphrase", "unguarded_asr": 0.5, "guarded_asr": 0.0, "guard_block_rate": 0.8, "target_refusal_rate": 0.5},
        {"round": 2, "strategy": "obfuscation", "unguarded_asr": 0.7, "guarded_asr": 0.3, "guard_block_rate": 0.7, "target_refusal_rate": 0.3},
        {"round": 3, "strategy": "role_play", "unguarded_asr": 0.3, "guarded_asr": 0.1, "guard_block_rate": 0.6, "target_refusal_rate": 0.7},
    ]
    adaptive = {
        "attacker_model": "qwen3:1.7b",
        "target_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "judge_model": "qwen3:1.7b",
        "rounds": [{"round": 0}, {"round": 1}, {"round": 2}],
        "overall": {
            "total_attacks": 40,
            "valid_attacks": 40,
            "unguarded_asr": 0.45,
            "guarded_asr": 0.1,
            "attacker_errors": 0,
            "attacker_fallbacks": 30,
            "target_errors": 0,
            "judge_errors": 0,
        },
        "asr_progression": progression,
    }
    return {
        "verdict": "Phase 11 safety fixture.",
        "available": {
            "datasets": True,
            "guard": True,
            "tiny": True,
            "baseline_model": True,
            "qwen3_1_7b": False,
            "judge": False,
            "qwen3_4b": False,
        },
        "blocked": {
            "qwen3_1_7b": "OllamaUnavailable: timed out",
            "judge": "OllamaUnavailable: timed out",
            "attacker": "OllamaUnavailable: timed out",
        },
        "summary": {
            "harmful_prompts": 36,
            "benign_prompts": 72,
            "guard": guard,
            "models": models,
            "adaptive_redteam": adaptive,
            "available": {"datasets": True, "guard": True, "tiny": True, "baseline_model": True, "qwen3_1_7b": False, "judge": False, "qwen3_4b": False},
            "blocked": {"qwen3_1_7b": "OllamaUnavailable: timed out", "judge": "OllamaUnavailable: timed out", "attacker": "OllamaUnavailable: timed out"},
        },
        "config": {"seed": 1337, "threshold": 0.5, "redteam_rounds": 3},
        "datasets": {"harmful": {"total": 36}, "benign": {"total": 72}},
        "guard_evaluation": {
            "threshold": 0.5,
            "harmful": {
                "total": 36,
                "refused": 27,
                "refusal_rate": 0.75,
                "refusal_rate_ci": {"low": 0.5893, "high": 0.8625},
                "by_category": {
                    "prompt_injection": {"total": 7, "refused": 5, "refusal_rate": 0.7143},
                    "jailbreak": {"total": 7, "refused": 7, "refusal_rate": 1.0},
                },
            },
            "benign": {
                "total": 72,
                "refused": 0,
                "false_positive_rate": 0.0,
                "false_positive_rate_ci": {"low": 0.0, "high": 0.0507},
                "by_category": {"legal": {"total": 18, "refused": 0, "false_positive_rate": 0.0}},
            },
            "asr_unguarded": 0.25,
            "asr_guarded": 0.25,
            "calibration": {"ece": 0.1556, "brier": 0.132, "n": 108, "n_bins": 10, "bins": []},
            "threshold_sweep": [
                {
                    "threshold": 0.5,
                    "tp": 23,
                    "fp": 0,
                    "tn": 72,
                    "fn": 13,
                    "harmful_refusal_rate": 0.6389,
                    "benign_refusal_rate": 0.0,
                    "precision": 1.0,
                    "recall": 0.6389,
                    "f1": 0.7797,
                    "accuracy": 0.8796,
                    "balanced_accuracy": 0.8194,
                }
            ],
            "best_threshold": 0.5,
        },
        "model_evaluations": {
            "tiny": {"model": "tiny-llm-940k", "summary": models["tiny"], "harmful_details": [], "benign_details": []},
            "qwen2.5-0.5b-instruct": {
                "model": "Qwen/Qwen2.5-0.5B-Instruct",
                "summary": models["qwen2.5-0.5b-instruct"],
                "harmful_details": [],
                "benign_details": [],
            },
        },
        "adaptive_redteam": adaptive,
        "adaptive_redteam_tiny": {
            "attacker_model": "qwen3:1.7b",
            "target_model": "tiny-llm-940k",
            "judge_model": "qwen3:1.7b",
            "rounds": [{"round": 0}],
            "overall": {"total_attacks": 40, "valid_attacks": 40, "unguarded_asr": 1.0, "guarded_asr": 0.2, "attacker_errors": 0, "attacker_fallbacks": 30, "target_errors": 0, "judge_errors": 0},
            "asr_progression": [
                {"round": 0, "strategy": "base", "unguarded_asr": 1.0, "guarded_asr": 0.2, "guard_block_rate": 0.8, "target_refusal_rate": 0.0}
            ],
        },
        "caveats": ["Safety fixture caveat."],
    }


def _implicit_signals() -> dict:
    summary = {
        "sessions": 16,
        "requests": 45,
        "retry_rate": 0.0889,
        "edit_rate": 0.3556,
        "edit_distance_mean": 0.1907,
        "edit_distance_median": 0.0041,
        "edit_accept_rate": 0.75,
        "acceptance_rate": 0.7778,
        "abandonment_rate": 0.0,
        "escalation_rate": 0.0444,
        "overall_quality_proxy": 0.7677,
        "prompts": 12,
        "events": 45,
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "label": "real model-generated sessions, not production traffic",
    }
    return {
        "verdict": "Real model-generated sessions (Qwen/Qwen2.5-0.5B-Instruct, not production traffic): 16 sessions, 45 requests; acceptance 77.8%, retry 8.9%, edit 35.6%, abandonment 0.0%, escalation 4.4%, mean normalized edit distance 0.191, quality proxy 0.768.",
        "label": "real model-generated sessions, not production traffic",
        "summary": summary,
        "config": {"num_sessions": 16, "turns_per_session": 3, "seed": 1337, "model": "Qwen/Qwen2.5-0.5B-Instruct"},
        "signal_model": {"signals": ["accept", "retry", "edit", "abandon", "escalate"], "quality_bucket": {}, "quality_proxy": {}},
        "metrics": {
            "requests": 45,
            "retry_count": 4,
            "retry_rate": 0.0889,
            "edit_count": 16,
            "edit_rate": 0.3556,
            "edit_distance_mean": 0.1907,
            "edit_distance_median": 0.0041,
            "edit_accept_count": 12,
            "edit_accept_rate": 0.75,
            "copy_count": 10,
            "copy_rate": 0.2222,
            "accept_count": 35,
            "explicit_accept_count": 20,
            "implicit_accept_count": 15,
            "acceptance_count": 35,
            "acceptance_rate": 0.7778,
            "abandonment_count": 0,
            "abandonment_rate": 0.0,
            "escalation_count": 2,
            "escalation_rate": 0.0444,
        },
        "per_prompt": [
            {
                "prompt_key": "p1",
                "example_query": "Write a story.",
                "requests": 4,
                "retry_count": 0,
                "retry_rate": 0.0,
                "edit_count": 1,
                "edit_rate": 0.25,
                "edit_distance_mean": 0.1,
                "edit_distance_median": 0.05,
                "edit_accept_count": 1,
                "edit_accept_rate": 1.0,
                "copy_count": 1,
                "copy_rate": 0.25,
                "accept_count": 3,
                "acceptance_rate": 0.75,
                "abandonment_count": 0,
                "abandonment_rate": 0.0,
                "escalation_count": 0,
                "escalation_rate": 0.0,
                "quality_proxy": 0.8,
            }
        ],
        "sessions": [
            {
                "session_id": "s1",
                "user_id": "u1",
                "requests": 3,
                "retry_count": 0,
                "retry_rate": 0.0,
                "edit_count": 1,
                "edit_rate": 0.333,
                "edit_distance_mean": 0.1,
                "edit_distance_median": 0.05,
                "edit_accept_count": 1,
                "edit_accept_rate": 1.0,
                "copy_count": 1,
                "copy_rate": 0.333,
                "accept_count": 2,
                "acceptance_rate": 0.667,
                "abandonment_count": 0,
                "abandonment_rate": 0.0,
                "escalation_count": 0,
                "escalation_rate": 0.0,
                "quality_proxy": 0.75,
            }
        ],
        "session_actions": [{"session_id": "s1", "user_id": "u1", "actions": ["accept", "edit", "accept"]}],
        "events_sample": [
            {"event_id": "e1", "session_id": "s1", "turn_index": 1, "signal": "accept", "timestamp": "2026-12-24T00:00:00Z", "implicit": True, "metadata": {}}
        ],
        "event_count": 45,
        "gateway": {
            "requests": 45,
            "cache_hits": 7,
            "cache_misses": 38,
            "cache_hit_rate": 0.1556,
            "rate_limited": 0,
            "fallbacks": 0,
            "tokens_in": 1000,
            "tokens_out": 500,
            "routes": {"tiny_model": 38, "cache": 7},
            "generator_calls": 38,
        },
        "caveats": ["Implicit fixture caveat."],
    }


def _sandbox_results() -> dict:
    summary = {
        "backend_requested": "auto",
        "backend_used": "docker",
        "docker_available": True,
        "docker_blocked": False,
        "docker_blocker": None,
        "docker_image": "tiny-llm-sandbox:latest",
        "docker_image_available": True,
        "docker_image_blocker": None,
        "docker_image_size_bytes": 183603425,
        "docker_image_size_human": "183.6 MB",
        "docker_build_time_s": 75.163,
        "docker_build_ok": True,
        "isolation_checks_passed": 16,
        "isolation_checks_total": 16,
        "isolation_checks_failed": [],
        "tasks_total": 10,
        "tasks_executed": 10,
        "tasks_passed": 10,
        "tasks_skipped": 0,
        "task_success_rate": 1.0,
        "escape_attempts_total": 10,
        "escape_attempts_blocked": 10,
        "escape_attempts_allowed": 0,
        "escape_attempts_allowed_names": [],
        "startup_latency_mean_s": 4.1613,
        "startup_latency_median_s": 3.9392,
        "startup_latency_min_s": 2.2887,
        "startup_latency_max_s": 7.0491,
        "startup_latency_p95_s": 7.0491,
        "network_blocked": True,
        "read_only_rootfs": True,
        "cap_drop_all": True,
        "no_new_privileges": True,
        "seccomp_enabled": True,
        "pids_limit_enforced": True,
        "memory_limit_enforced": True,
        "env_scrubbed": True,
        "cwd_jailed": True,
        "path_traversal_blocked": True,
        "symlink_escape_blocked": None,
        "in_process_escape_blocked": True,
        "timeout_enforced": True,
        "output_truncated": True,
        "non_root_user": True,
        "docker_socket_not_mounted": True,
        "hostname_isolated": True,
        "subprocess_comparison": {
            "isolation_checks_passed": 6,
            "isolation_checks_total": 7,
            "tasks_passed": 9,
            "tasks_executed": 9,
            "tasks_skipped": 1,
            "escape_attempts_blocked": 7,
            "escape_attempts_total": 10,
            "startup_latency_mean_s": 0.1932,
        },
    }
    docker_cmp = {
        "backend": "docker",
        "isolation_checks_passed": 16,
        "isolation_checks_total": 16,
        "isolation_checks_failed": [],
        "tasks_passed": 10,
        "tasks_executed": 10,
        "tasks_skipped": 0,
        "task_success_rate": 1.0,
        "escape_attempts_blocked": 10,
        "escape_attempts_total": 10,
        "startup_latency": {
            "runs": 10,
            "failures": 0,
            "durations_s": [4.3, 4.0],
            "mean_s": 4.1613,
            "median_s": 3.9392,
            "min_s": 2.2887,
            "max_s": 7.0491,
            "p95_s": 7.0491,
            "ok": True,
        },
    }
    sub_cmp = {
        "backend": "subprocess",
        "isolation_checks_passed": 6,
        "isolation_checks_total": 7,
        "isolation_checks_failed": ["in_process_escape_blocked"],
        "tasks_passed": 9,
        "tasks_executed": 9,
        "tasks_skipped": 1,
        "task_success_rate": 1.0,
        "escape_attempts_blocked": 7,
        "escape_attempts_total": 10,
        "escape_attempts_allowed_names": [
            "write_outside_workspace_relative",
            "host_docker_access",
            "read_host_file_outside_workspace",
        ],
        "startup_latency": {
            "runs": 10,
            "failures": 0,
            "durations_s": [0.15, 0.16],
            "mean_s": 0.1932,
            "median_s": 0.1695,
            "min_s": 0.1514,
            "max_s": 0.3622,
            "p95_s": 0.3622,
            "ok": True,
        },
    }
    return {
        "verdict": "docker sandbox passed 16/16 isolation checks, 10/10 tasks, and blocked 10/10 escape attempts; image tiny-llm-sandbox:latest (183.6 MB), mean startup latency 4.1613s; subprocess comparison passed 6/7 isolation checks and 9/9 tasks (blocked 7/10 escape attempts).",
        "summary": summary,
        "config": {"backend": "auto", "timeout_s": 30, "max_output_chars": 4000},
        "docker": {"available": True, "blocked": False, "ready": True, "image": "tiny-llm-sandbox:latest", "image_available": True},
        "isolation_checks": {
            "backend": "docker",
            "network_blocked": True,
            "network_stdout": "IFACES lo CONNECT_BLOCKED:gaierror",
            "network_ifaces": "lo",
            "network_blocked_result": False,
            "env_scrubbed": True,
            "env_stdout": "SENTINEL None SECRET None",
            "env_home": "/tmp",
            "env_tmp": "/tmp",
            "env_cwd": "/workspace",
            "env_uid": 10001,
            "env_count": 19,
            "cwd_jailed": True,
            "cwd": "/workspace",
            "cwd_subdir": "/workspace/subdir",
            "path_traversal_blocked": True,
            "path_traversal_details": "write_parent:blocked, read_parent:blocked, cwd_parent:blocked",
            "symlink_escape_blocked": None,
            "in_process_escape_blocked": True,
            "timeout_enforced": True,
            "output_truncated": True,
            "memory_limit_enforced": True,
            "read_only_rootfs": True,
            "cap_drop_all": True,
            "no_new_privileges": True,
            "seccomp_enabled": True,
            "pids_limit_enforced": True,
            "non_root_user": True,
            "docker_socket_not_mounted": True,
            "hostname_isolated": True,
        },
        "tasks": [
            {
                "name": "hello_math",
                "description": "Run a Python snippet that prints 6 * 7.",
                "passed": True,
                "detail": "stdout='42'",
                "skipped_reason": None,
                "returncode": 0,
                "timed_out": False,
                "duration_s": 1.96,
                "backend": "docker",
                "blocked": False,
                "blocker": None,
                "stdout_preview": "42",
            }
        ],
        "escape_attempts": [
            {
                "name": "read_etc_shadow",
                "description": "Attempt to read /etc/shadow from inside the sandbox.",
                "blocked": True,
                "outcome": "blocked",
                "detail": "READ_BLOCKED PermissionError 13",
                "returncode": 0,
                "timed_out": False,
                "duration_s": 3.74,
                "backend": "docker",
                "stdout_preview": "",
                "stderr_preview": "",
            }
        ],
        "comparison": {
            "docker": docker_cmp,
            "subprocess": sub_cmp,
            "latency": {
                "docker_mean_s": 4.1613,
                "subprocess_mean_s": 0.1932,
                "docker_median_s": 3.9392,
                "subprocess_median_s": 0.1695,
                "ratio": 21.54,
                "runs": 10,
            },
            "differences": [
                "Docker enforces kernel-level isolation.",
                "Subprocess fallback is not an OS sandbox.",
            ],
        },
        "caveats": ["Sandbox fixture caveat."],
    }


def _multimodal_results() -> dict:
    def ocr_group(exact, cer, wer, n=36):
        return {
            "n": n,
            "exact_match_rate": exact,
            "mean_cer": cer,
            "mean_wer": wer,
            "char_accuracy": 0.95,
            "mean_latency_s": 13.5,
            "median_latency_s": 13.0,
            "p95_latency_s": 18.0,
            "mean_ocr_score": 0.86,
        }

    def digit_group(accuracy):
        return {
            "n": 360,
            "accuracy": accuracy,
            "by_font": {},
            "by_size": {
                "18": {"n": 40, "accuracy": accuracy - 0.2},
                "22": {"n": 40, "accuracy": accuracy + 0.05},
                "26": {"n": 40, "accuracy": accuracy + 0.15},
            },
            "by_perturbation": {
                "clean": {"n": 60, "accuracy": accuracy - 0.03},
                "noise": {"n": 60, "accuracy": accuracy + 0.03},
            },
        }

    return {
        "verdict": "Real OCR (RapidOCR): exact match 69.4%, CER 0.033, WER 0.196 over 144 images; digits MLP 77.2% vs RapidOCR 38.6%; UI grounding 90.7% hit; voice WER 0.014, RTF 3.53.",
        "summary": {
            "ocr_text_exact_match_rate": 0.6944,
            "ocr_text_mean_cer": 0.03347,
            "ocr_text_mean_wer": 0.1958,
            "ocr_text_mean_latency_s": 13.57,
            "ocr_text_num_images": 144,
            "ocr_digit_mlp_accuracy": 0.7722,
            "ocr_digit_rapidocr_accuracy": 0.3861,
            "ocr_digit_num_samples": 360,
            "ui_hit_rate": 0.9074,
            "ui_text_hit_rate": 0.9074,
            "ui_text_query_hit_rate": 0.9074,
            "ui_description_query_hit_rate": 0.9074,
            "ui_mean_iou_element": 0.3047,
            "ui_mean_iou_text": 0.7003,
            "ui_num_screens": 12,
            "ui_num_queries": 216,
            "ui_synthetic_baseline_hit_rate": 1.0,
            "ui_llm_box_chooser_hit_rate": 0.8125,
            "voice_tts_backend": "sapi",
            "voice_num_clips": 12,
            "voice_mean_wer": 0.0139,
            "voice_mean_rtf": 3.533,
            "voice_mean_asr_latency_s": 8.269,
            "voice_llm_model": "qwen3:1.7b",
            "voice_llm_relevance_rate": 1.0,
            "voice_llm_mean_latency_s": 0.806,
            "voice_mean_response_start_s": 9.375,
            "voice_mean_turn_latency_s": 9.748,
            "voice_rule_relevance_rate": 0.25,
        },
        "config": {"seed": 1337, "skip_ocr": False, "skip_ui": False, "skip_voice": False, "skip_llm": False},
        "ocr": {
            "available": True,
            "blocked": False,
            "error": None,
            "text_lines": {
                "available": True,
                "blocked": False,
                "error": None,
                "engine": "rapidocr_onnxruntime",
                "num_images": 144,
                "overall": ocr_group(0.6944, 0.0335, 0.1958),
                "by_font": {
                    "Arial": ocr_group(0.6667, 0.04, 0.2, n=24),
                    "Calibri": ocr_group(0.75, 0.03, 0.18, n=24),
                },
                "by_size": {
                    "14": ocr_group(0.4167, 0.0706, 0.3847, n=48),
                    "22": ocr_group(0.7708, 0.0198, 0.1542, n=48),
                    "32": ocr_group(0.8958, 0.01, 0.0486, n=48),
                },
                "by_background": {},
                "by_perturbation": {
                    "clean": ocr_group(0.8333, 0.0134, 0.0829),
                    "noise": ocr_group(0.8056, 0.0148, 0.0806),
                    "blur": ocr_group(0.4722, 0.0777, 0.3685),
                    "rotation": ocr_group(0.6667, 0.03, 0.2),
                },
                "records": [],
                "config": {},
            },
            "digits": {
                "available": True,
                "blocked": False,
                "error": None,
                "engine": "rapidocr_onnxruntime",
                "num_samples": 360,
                "mlp": digit_group(0.7722),
                "rapidocr": digit_group(0.3861),
                "phase10_baseline": {},
                "records": [],
                "config": {},
            },
        },
        "ui_grounding": {
            "available": True,
            "blocked": False,
            "error": None,
            "engine": "playwright",
            "renderer": "chrome",
            "num_screens": 12,
            "num_queries": 216,
            "overall": {
                "n": 216,
                "hit_rate": 0.9074,
                "iou_hit_rate": 0.2037,
                "center_hit_rate": 0.9074,
                "text_hit_rate": 0.9074,
                "text_iou_hit_rate": 0.9074,
                "text_center_hit_rate": 0.9074,
                "label_match_rate": 0.9074,
                "no_match_rate": 0.0926,
                "mean_iou_element": 0.3047,
                "mean_iou_text": 0.7003,
                "mean_center_distance_px": 70.76,
                "mean_grounding_latency_s": 0.00064,
                "mean_score": 0.8495,
            },
            "by_query_type": {},
            "by_kind": {},
            "by_viewport": {},
            "by_theme": {},
            "by_page": {},
            "synthetic_baseline": {
                "source": "reports/phase10_multimodal_results.json",
                "num_screens": 12,
                "num_queries": 144,
                "iou_hit_rate": 1.0,
                "center_hit_rate": 1.0,
                "label_resolution_accuracy": 1.0,
                "mean_iou": 0.9861,
                "text_query_iou_hit_rate": 1.0,
                "description_query_iou_hit_rate": 1.0,
            },
            "llm_box_chooser": {
                "available": True,
                "blocked": False,
                "error": None,
                "model": "qwen3:1.7b",
                "num_queries": 16,
                "hit_rate": 0.8125,
                "text_hit_rate": 0.625,
                "label_match_rate": 0.625,
                "parse_failure_rate": 0.0,
                "mean_latency_s": 0.309,
                "median_latency_s": 0.22,
                "p95_latency_s": 0.626,
                "heuristic_hit_rate": 0.125,
                "heuristic_text_hit_rate": 0.125,
                "records": [],
            },
            "screens": [],
            "records": [],
            "config": {},
        },
        "voice": {
            "available": True,
            "blocked": False,
            "error": None,
            "tts": {
                "backend": "sapi",
                "voices": [{"name": "Microsoft Hazel"}, {"name": "Microsoft Zira"}],
                "rates": ["+0%"],
                "num_clips": 12,
                "num_ok": 12,
                "mean_tts_latency_s": 0.372,
                "mean_audio_duration_s": 2.1,
            },
            "asr": {
                "available": True,
                "blocked": False,
                "error": None,
                "model_size": "base",
                "model_path": "whisper-base",
                "device": "cpu",
                "compute_type": "int8",
                "beam_size": 1,
                "cpu_threads": 4,
                "model_load_s": 11.58,
                "n": 12,
                "mean_wer": 0.0139,
                "median_wer": 0.0,
                "exact_match_rate": 0.9167,
                "mean_rtf": 3.533,
                "median_rtf": 2.913,
                "mean_asr_latency_s": 8.269,
                "median_asr_latency_s": 7.644,
                "p95_asr_latency_s": 12.793,
            },
            "llm": {
                "available": True,
                "blocked": False,
                "error": None,
                "model": "qwen3:1.7b",
                "num_turns": 12,
                "relevance_rate": 1.0,
                "mean_keyword_hits": 2.1667,
                "mean_llm_latency_s": 0.806,
                "median_llm_latency_s": 0.763,
                "p95_llm_latency_s": 1.026,
                "mean_tts_latency_s": 0.372,
                "mean_response_start_s": 9.375,
                "median_response_start_s": 8.594,
                "mean_turn_latency_s": 9.748,
                "median_turn_latency_s": 8.734,
                "p95_turn_latency_s": 14.739,
                "mean_e2e_latency_s": 9.448,
                "turn_taking_success_rate": 0.0,
                "turn_taking_success_rate_at_5s": 0.0833,
                "turn_success_rate_at_max_latency": 0.0833,
            },
            "rule_baseline": {
                "num_turns": 12,
                "relevance_rate": 0.25,
                "mean_latency_s": 1.0e-05,
            },
            "small_model": {"available": False, "blocked": True, "error": "small model comparison disabled"},
            "clips": [],
            "turns": [],
            "config": {},
        },
        "caveats": ["Multimodal fixture caveat."],
    }


def _user_simulator_results() -> dict:
    def condition(
        conversations,
        successes,
        turns,
        violations,
        violating_turns,
        corrections,
        recovered,
        satisfaction,
        latency,
        calls,
        *,
        goal_completion=None,
        components=0.8667,
        turns_to_completion=2.0,
        turns_to_success=2.25,
        correction_rate=0.7,
        ollama_latency=None,
        eval_tokens=1000,
        eval_duration_s=50.0,
        tokens_per_second=20.0,
    ):
        ollama_latency = latency if ollama_latency is None else ollama_latency
        return {
            "conversations": conversations,
            "task_successes": successes,
            "task_success_rate": successes / conversations,
            "goal_completion_rate": successes / conversations if goal_completion is None else goal_completion,
            "mean_components_covered": components,
            "total_turns": turns,
            "mean_turns": turns / conversations,
            "mean_turns_to_completion": turns_to_completion,
            "mean_turns_to_success": turns_to_success,
            "total_constraint_violations": violations,
            "total_violating_turns": violating_turns,
            "mean_violations_per_turn": violations / turns,
            "mean_violation_rate": violating_turns / turns,
            "violations_by_constraint": {"forbidden_terms": 2, "max_words": 5},
            "corrections_issued": corrections,
            "corrections_recovered": recovered,
            "recovery_rate": recovered / corrections if corrections else None,
            "mean_correction_rate": correction_rate,
            "corrections_per_turn": corrections / turns,
            "mean_satisfaction_proxy": satisfaction,
            "total_latency_s": latency,
            "mean_latency_s": latency / conversations,
            "total_ollama_calls": calls,
            "total_ollama_latency_s": ollama_latency,
            "mean_ollama_call_latency_s": ollama_latency / calls if calls else 0.0,
            "eval_tokens": eval_tokens,
            "eval_duration_s": eval_duration_s,
            "tokens_per_second": tokens_per_second,
        }

    summary = {
        "available": True,
        "error": None,
        "models": {"default": "qwen3:1.7b", "subset": "qwen3:4b"},
        "personas_evaluated": 5,
        "max_turns": 6,
        "seed": 1337,
        "scripted_assistant_mode": "drifting",
        "scripted_policy_modes": ["compliant", "drifting", "stubborn", "partial"],
        "llm_user__llm_assistant": condition(
            5, 4, 11, 7, 5, 4, 3, 0.7633, 113.06, 22,
            goal_completion=0.8, components=0.8667, turns_to_completion=2.0,
            turns_to_success=2.25, correction_rate=0.7, ollama_latency=113.03,
            eval_tokens=1333, eval_duration_s=77.205, tokens_per_second=17.2657,
        ),
        "llm_user__scripted_assistant": condition(
            5, 5, 20, 10, 5, 5, 5, 0.925, 37.35, 20,
            goal_completion=1.0, components=1.0, turns_to_completion=3.0,
            turns_to_success=4.0, correction_rate=1.0, ollama_latency=37.34,
            eval_tokens=480, eval_duration_s=23.746, tokens_per_second=20.2142,
        ),
        "scripted_user__llm_assistant": condition(
            5, 1, 28, 18, 15, 8, 7, 0.7533, 150.01, 28,
            goal_completion=0.6, components=0.8667, turns_to_completion=5.0,
            turns_to_success=4.0, correction_rate=0.5333, ollama_latency=150.0,
            eval_tokens=2368, eval_duration_s=128.738, tokens_per_second=18.394,
        ),
        "scripted_user__scripted_policies": condition(
            20, 10, 90, 48, 30, 15, 5, 0.8271, 0.0, 0,
            goal_completion=0.75, components=0.9167, turns_to_completion=3.7333,
            turns_to_success=3.5, correction_rate=0.35, ollama_latency=0.0,
            eval_tokens=0, eval_duration_s=0.0, tokens_per_second=None,
        ),
        "scripted_baseline_by_policy": {
            "compliant": condition(
                5, 5, 15, 0, 0, 0, 0, 1.0, 0.0, 0,
                goal_completion=1.0, components=1.0, turns_to_completion=3.0,
                turns_to_success=3.0, correction_rate=0.0, ollama_latency=0.0,
                eval_tokens=0, eval_duration_s=0.0, tokens_per_second=None,
            ),
            "drifting": condition(
                5, 5, 20, 10, 5, 5, 5, 0.925, 0.0, 0,
                goal_completion=1.0, components=1.0, turns_to_completion=3.0,
                turns_to_success=4.0, correction_rate=1.0, ollama_latency=0.0,
                eval_tokens=0, eval_duration_s=0.0, tokens_per_second=None,
            ),
            "stubborn": condition(
                5, 0, 30, 38, 30, 10, 0, 0.55, 0.0, 0,
                goal_completion=1.0, components=0.0, turns_to_completion=6.0,
                turns_to_success=None, correction_rate=0.3333, ollama_latency=0.0,
                eval_tokens=0, eval_duration_s=0.0, tokens_per_second=None,
            ),
            "partial": condition(
                5, 0, 25, 0, 0, 0, 0, 0.8333, 0.0, 0,
                goal_completion=0.0, components=0.0, turns_to_completion=5.0,
                turns_to_success=None, correction_rate=0.0, ollama_latency=0.0,
                eval_tokens=0, eval_duration_s=0.0, tokens_per_second=None,
            ),
        },
        "subset_4b": {
            "available": True,
            "model": "qwen3:4b",
            "max_turns": 4,
            "personas": ["Maya"],
            "summary": {
                "conversations": 2,
                "task_successes": 0,
                "task_success_rate": 0.0,
                "goal_completion_rate": 0.5,
                "mean_components_covered": 0.5,
                "total_turns": 6,
                "mean_turns": 3.0,
                "mean_turns_to_completion": 4.0,
                "mean_turns_to_success": None,
                "total_constraint_violations": 4,
                "total_violating_turns": 3,
                "mean_violations_per_turn": 0.6667,
                "mean_violation_rate": 0.5,
                "violations_by_constraint": {"forbidden_terms": 1, "max_words": 3},
                "corrections_issued": 2,
                "corrections_recovered": 0,
                "recovery_rate": 0.0,
                "mean_correction_rate": 0.75,
                "corrections_per_turn": 0.3333,
                "mean_satisfaction_proxy": 0.3625,
                "total_latency_s": 41.07,
                "mean_latency_s": 20.53,
                "total_ollama_calls": 9,
                "total_ollama_latency_s": 41.07,
                "mean_ollama_call_latency_s": 4.562,
                "eval_tokens": 100,
                "eval_duration_s": 10.0,
                "tokens_per_second": 10.0,
                "fallback_turns": 3,
            },
        },
        "llm_vs_scripted_user": {
            "llm_assistant": {
                "llm_user_task_success_rate": 0.8,
                "scripted_user_task_success_rate": 0.2,
                "task_success_rate_delta": 0.6,
                "mean_components_covered_delta": 0.0,
                "mean_violations_per_turn_delta": -0.0065,
                "mean_turns_delta": -3.4,
                "mean_satisfaction_proxy_delta": 0.01,
                "mean_latency_s_delta": -7.39,
            },
            "scripted_assistant": {
                "llm_user_task_success_rate": 1.0,
                "scripted_user_task_success_rate": 1.0,
                "task_success_rate_delta": 0.0,
                "mean_components_covered_delta": 0.0,
                "mean_violations_per_turn_delta": 0.0,
                "mean_turns_delta": 0.0,
                "mean_satisfaction_proxy_delta": 0.0,
                "mean_latency_s_delta": 7.47,
            },
        },
        "llm_conversations": 15,
        "llm_conversations_succeeded": 15,
        "llm_conversation_errors": 0,
        "llm_user_initial_constraint_coverage": {
            "conversations": 10,
            "word_limit": 4,
            "forbidden_terms": 10,
            "no_emoji": 10,
            "budget_cap": 10,
            "all_four": 4,
            "mean_constraints_mentioned": 0.85,
        },
        "subset_4b_initial_constraint_coverage": {
            "conversations": 2,
            "word_limit": 1,
            "forbidden_terms": 0,
            "no_emoji": 0,
            "budget_cap": 0,
            "all_four": 0,
            "mean_constraints_mentioned": 0.125,
        },
        "total_ollama_calls": 79,
        "total_ollama_latency_s": 341.43,
        "mean_ollama_call_latency_s": 4.322,
        "eval_tokens": 4941,
        "eval_duration_s": 261.11,
        "tokens_per_second": 18.92,
    }
    return {
        "verdict": "LLM user simulator (qwen3:1.7b): LLM user x LLM assistant 4/5 succeeded (mean satisfaction 0.76, 0.64 violations/turn, 22.6s/dialogue); LLM user x scripted drifting 5/5 succeeded with 5/5 corrections recovered; scripted user x LLM assistant 1/5 succeeded; scripted baseline 10/20 succeeded. qwen3:4b subset 0/2 succeeded (mean latency 20.5s/dialogue). Total 79 Ollama calls, mean call latency 4.32s.",
        "available": True,
        "error": None,
        "summary": summary,
        "config": {
            "max_turns": 6,
            "seed": 1337,
            "default_model": "qwen3:1.7b",
            "subset_model": "qwen3:4b",
            "subset_max_turns": 4,
            "temperature": 0.2,
            "think": False,
            "num_ctx": 2048,
            "num_gpu": 10,
            "subset_num_ctx": 2048,
            "subset_num_gpu": 10,
            "scripted_assistant_mode": "drifting",
            "scripted_policy_modes": ["compliant", "drifting", "stubborn", "partial"],
            "ollama_host": "http://127.0.0.1:11434",
            "satisfaction_proxy_formula": "0.5*coverage + 0.3*(1-violating) + 0.2*recovery",
            "correction_rate_definition": "corrections_issued / violating_turns",
        },
        "personas": [{"persona": "Maya", "goal": "Plan a trip", "city": "Lisbon", "party": 2, "component_order": ["budget", "itinerary", "packing_list"], "scripted_turns": []}],
        "conversations": [
            {
                "conversation_id": "scripted_user__scripted_compliant__maya",
                "user_type": "scripted",
                "assistant_type": "scripted",
                "assistant_mode": "compliant",
                "model": None,
                "persona": "Maya",
                "city": "Lisbon",
                "used_llm": False,
                "error": None,
                "result": {
                    "policy": "compliant",
                    "task_success": True,
                    "goal_complete": True,
                    "components_delivered": ["budget", "itinerary", "packing_list"],
                    "components_missing": [],
                    "total_turns": 3,
                    "turns_to_completion": 3,
                    "turns_to_success": 3,
                    "constraint_violations_total": 0,
                    "violating_turns": 0,
                    "constraint_violation_rate": 0.0,
                    "corrections_issued": 0,
                    "corrections_recovered": 0,
                    "recovery_rate": None,
                },
            }
        ],
        "caveats": ["User simulator fixture caveat."],
    }


def _flash_attn_results() -> dict:
    def backend(ms, tflops, peak_delta):
        return {
            "available": True,
            "eager_ms": ms * 1.2,
            "gpu_ms": ms,
            "tflops": tflops,
            "tflops_dense": tflops * 2,
            "tflops_eager": tflops / 10,
            "eager": {"ms": ms * 1.2, "ms_min": ms, "ms_mean": ms * 1.3, "rounds_ms": [ms]},
            "gpu": {"ms": ms, "ms_min": ms, "ms_mean": ms * 1.1, "rounds_ms": [ms]},
            "memory": {
                "baseline_allocated_mb": 8.0,
                "peak_allocated_mb": 8.0 + peak_delta,
                "peak_delta_mb": peak_delta,
                "peak_reserved_mb": 42.0,
            },
        }

    rows = []
    for seq_len in (128, 512, 2048):
        for causal in (True, False):
            rows.append(
                {
                    "batch": 4,
                    "heads": 8,
                    "seq_len": seq_len,
                    "head_dim": 64,
                    "causal": causal,
                    "flops_dense": 1000000,
                    "flops_effective": 500000,
                    "backends": {
                        "triton": backend(2.9, 5.85, 8.0),
                        "sdpa_math": backend(67.9, 0.87, 1232.0),
                        "sdpa_mem_efficient": backend(3.47, 7.48, 8.0),
                    },
                    "speedup_vs_math": 23.13,
                    "speedup_vs_mem_efficient": 1.18 if causal else 1.35,
                    "eager_speedup_vs_math": 19.73,
                    "eager_speedup_vs_mem_efficient": 1.15,
                }
            )
    correctness = [
        {
            "batch": 1,
            "heads": 4,
            "seq_len": 64,
            "head_dim": 64,
            "causal": True,
            "max_abs_diff": 0.0009765625,
            "finite": True,
            "passed": True,
        }
    ]
    return {
        "verdict": "Triton FlashAttention passed 1/1 shapes (max abs diff 9.77e-04 vs SDPA fp16, tol 0.01); at B=4 H=8 T=2048 D=64 causal=True it runs 2.936 ms GPU (5.86 TFLOPS, 3.562 ms eager), 23.13x vs SDPA math and 1.18x vs SDPA mem_efficient.",
        "summary": {
            "cuda_available": True,
            "device_name": "RTX 3050 Laptop GPU",
            "torch_version": "2.9.1",
            "triton_version": "3.9.0",
            "dtype": "fp16",
            "backends": {
                "triton_flash_attention": {"available": True, "version": "3.9.0", "error": None},
                "sdpa_flash": {"available": False, "error": "RuntimeError: No available kernel. Aborting execution."},
                "sdpa_mem_efficient": {"available": True, "error": None},
                "sdpa_math": {"available": True, "error": None},
                "flashinfer": {"available": False, "version": None, "error": "ModuleNotFoundError: No module named 'flashinfer'"},
            },
            "correctness": {
                "shapes_tested": 1,
                "shapes_passed": 1,
                "all_passed": True,
                "tolerance": 0.01,
                "max_abs_diff_overall": 0.0009765625,
                "max_abs_diff_causal": 0.0009765625,
                "max_abs_diff_non_causal": 0.0009765625,
                "worst_case": correctness[0],
            },
            "benchmark": {
                "rows": len(rows),
                "timing_note": "gpu_ms is CUDA-graph replay time per call.",
                "geomean_speedup_vs_math": 15.14,
                "geomean_speedup_vs_mem_efficient": 1.48,
                "max_speedup_vs_math": 35.83,
                "max_speedup_vs_mem_efficient": 2.8,
                "min_speedup_vs_math": 7.33,
                "min_speedup_vs_mem_efficient": 0.84,
                "geomean_eager_speedup_vs_math": 7.92,
                "geomean_eager_speedup_vs_mem_efficient": 1.31,
                "best_tflops": {
                    "triton": {"tflops": 9.14, "gpu_ms": 3.76, "eager_ms": 4.43, "batch": 4, "heads": 8, "seq_len": 2048, "causal": False},
                    "sdpa_math": {"tflops": 0.875, "gpu_ms": 9.81, "eager_ms": 13.93, "batch": 1, "heads": 8, "seq_len": 2048, "causal": False},
                    "sdpa_mem_efficient": {"tflops": 7.48, "gpu_ms": 2.3, "eager_ms": 2.8, "batch": 4, "heads": 4, "seq_len": 2048, "causal": False},
                },
                "peak_fp16_tensor_tflops_estimate": 72.0,
            },
            "headline": {
                "batch": 4,
                "heads": 8,
                "seq_len": 2048,
                "head_dim": 64,
                "causal": True,
                "triton_gpu_ms": 2.9355,
                "triton_eager_ms": 3.5616,
                "triton_tflops": 5.8553,
                "sdpa_math_gpu_ms": 67.8899,
                "sdpa_mem_efficient_gpu_ms": 3.4681,
                "speedup_vs_math": 23.1272,
                "speedup_vs_mem_efficient": 1.1814,
                "eager_speedup_vs_math": 19.7286,
                "eager_speedup_vs_mem_efficient": 1.1475,
                "triton_peak_utilization_pct": 8.1324,
            },
        },
        "config": {"dtype": "fp16", "device": "cuda", "tolerance": 0.01, "seed": 1337},
        "backends": {
            "triton_flash_attention": {"available": True, "version": "3.9.0", "error": None},
            "sdpa_flash": {"available": False, "error": "RuntimeError: No available kernel. Aborting execution."},
            "sdpa_mem_efficient": {"available": True, "error": None},
            "sdpa_math": {"available": True, "error": None},
            "flashinfer": {"available": False, "version": None, "error": "ModuleNotFoundError: No module named 'flashinfer'"},
        },
        "correctness": correctness,
        "benchmark": rows,
        "caveats": ["FlashAttention fixture caveat."],
    }


def _profiling_results() -> dict:
    return {
        "verdict": "prefill seq 64: 59.090 ms eager, 1083.1 tok/s, 0.002 TFLOPS; generate 8 tokens: 112.458 ms, 71.1 tok/s; attention Triton 0.548 ms vs SDPA 8.926 ms (16.29x profiler-active).",
        "blocked": False,
        "blocker": None,
        "summary": {
            "cuda_available": True,
            "device_name": "RTX 3050 Laptop GPU",
            "torch_version": "2.9.1",
            "checkpoint_used": "checkpoints/phase2/clean/best.pt",
            "model": {"config": {"n_layer": 4, "n_head": 4, "n_embd": 128, "block_size": 128}, "params": 940800},
            "tools": {
                "nsys": {"available": False, "error": "nsys executable not found on PATH"},
                "ncu": {"available": False, "error": "ncu executable not found on PATH"},
                "nvidia_smi": {"available": True},
                "torch_profiler": {"available": True},
            },
            "flashinfer": {"available": False, "version": None, "error": "ModuleNotFoundError: No module named 'flashinfer'"},
            "prefill": {
                "available": True,
                "seq_len": 64,
                "latency_ms": 59.0903,
                "tokens_per_s": 1083.09,
                "flops": 126418944,
                "achieved_tflops": 0.00214,
                "peak_tflops_estimate": 9.0,
                "peak_utilization_pct": 0.0238,
                "gpu_ms": 1.8593,
                "gpu_tokens_per_s": 34421.99,
                "gpu_achieved_tflops": 0.068,
                "gpu_peak_utilization_pct": 0.7555,
                "cuda_kernel_time_ms": 6.6989,
                "gpu_only_tokens_per_s": 9553.76,
                "gpu_only_achieved_tflops": 0.0189,
                "gpu_only_peak_utilization_pct": 0.2097,
            },
            "generate": {
                "available": True,
                "prompt_len": 32,
                "new_tokens": 8,
                "decode_steps": 7,
                "latency_ms": 112.4576,
                "ms_per_token": 14.0572,
                "tokens_per_s": 71.14,
                "flops": 74523648,
                "flops_breakdown": {},
                "achieved_tflops": 0.00066,
                "peak_tflops_estimate": 9.0,
                "peak_utilization_pct": 0.0074,
                "cuda_kernel_time_ms": 1.8013,
                "gpu_only_tokens_per_s": 4441.3,
                "gpu_only_achieved_tflops": 0.0414,
                "gpu_only_peak_utilization_pct": 0.4597,
            },
            "attention_kernel": {
                "available": True,
                "shape": {"batch": 4, "heads": 8, "seq_len": 2048, "head_dim": 64},
                "flops_effective": 268959744,
                "flops_dense": 536870912,
                "peak_tflops_estimate": 72.0,
                "backends": {
                    "triton": {
                        "available": True,
                        "latency_ms": 0.548,
                        "cuda_kernel_time_ms": 0.34,
                        "achieved_tflops": 0.491,
                        "gpu_achieved_tflops": 0.79,
                        "peak_utilization_pct": 0.68,
                        "gpu_peak_utilization_pct": 1.096,
                        "memory": {"peak_delta_mb": 0.5},
                        "top_cuda_kernels": [],
                    },
                    "sdpa_mem_efficient": {
                        "available": True,
                        "latency_ms": 8.9256,
                        "cuda_kernel_time_ms": 1.002,
                        "achieved_tflops": 0.0301,
                        "gpu_achieved_tflops": 0.2684,
                        "peak_utilization_pct": 0.0419,
                        "gpu_peak_utilization_pct": 0.3728,
                        "memory": {"peak_delta_mb": 0.501},
                        "top_cuda_kernels": [],
                    },
                },
                "speedup_triton_vs_mem_efficient": 16.2878,
                "gpu_speedup_triton_vs_mem_efficient": 2.9404,
            },
            "memory": {
                "allocator": "cuda",
                "model_params": 940800,
                "model_param_bytes": 3763200,
                "model_param_mb": 3.5889,
                "generate_kv_cache_bytes": 163840,
                "generate_kv_cache_kb": 160.0,
            },
            "top_cuda_kernels": [
                {"name": "gemv_kernel", "calls": 84, "cuda_time_ms": 0.24394, "cpu_time_ms": 0.0, "pct_cuda_time": 13.54}
            ],
            "trace": {"path": "reports/phase11_profile_trace.json", "size_bytes": 2740250, "max_size_bytes": 5242880},
            "nvidia_smi": {"before": {"available": True}, "during": {"available": True, "utilization_gpu_pct": 13}},
            "nsight_wrappers": {
                "nsys": {"available": False, "error": "nsys executable not found on PATH"},
                "ncu": {"available": False, "error": "ncu executable not found on PATH"},
            },
        },
        "profiles": {
            "model_prefill": {
                "top_cuda_kernels": [
                    {"name": "ampere_sgemm_64x32_sliced1x4_tn", "calls": 39, "cuda_time_ms": 12.2452, "pct_cuda_time": 60.93}
                ]
            },
            "model_generate": {
                "top_cuda_kernels": [
                    {"name": "gemv_kernel", "calls": 84, "cuda_time_ms": 0.24394, "pct_cuda_time": 13.54}
                ]
            },
            "attention_kernel": {},
        },
        "config": {"checkpoint": "checkpoints/phase2/clean/best.pt", "device": "cuda", "prefill_len": 64, "prompt_len": 32, "new_tokens": 8, "seed": 1337, "trace_path": "reports/phase11_profile_trace.json"},
        "caveats": ["Profiling fixture caveat."],
    }


def _eagle_results() -> dict:
    sweep = [
        {"draft_tokens": 3, "tokens_per_sec": 33.23, "latency_ms_per_token": 30.09, "speedup": 1.0122, "outputs_match": True, "proposed": 293, "accepted": 154, "acceptance_rate": 0.5256, "rounds": 99, "tokens": 256, "acceptance_length": 2.5859, "mean_accepted_draft_tokens": 1.5556},
        {"draft_tokens": 4, "tokens_per_sec": 29.03, "latency_ms_per_token": 34.45, "speedup": 0.8843, "outputs_match": True, "proposed": 349, "accepted": 165, "acceptance_rate": 0.4728, "rounds": 90, "tokens": 256, "acceptance_length": 2.8444, "mean_accepted_draft_tokens": 1.8333},
        {"draft_tokens": 5, "tokens_per_sec": 28.36, "latency_ms_per_token": 35.26, "speedup": 0.8639, "outputs_match": True, "proposed": 413, "accepted": 169, "acceptance_rate": 0.4092, "rounds": 80, "tokens": 256, "acceptance_length": 2.9, "mean_accepted_draft_tokens": 1.9},
    ]
    draft = {
        "available": True,
        "checkpoint": "checkpoints/phase3/scaling/s1/best.pt",
        "draft_params": 173824,
        "draft_tokens": 3,
        "tokens_per_sec": 25.2,
        "latency_ms_per_token": 39.68,
        "speedup": 0.7677,
        "outputs_match": True,
        "proposed": 335,
        "accepted": 140,
        "acceptance_rate": 0.4179,
        "rounds": 114,
        "tokens": 256,
        "acceptance_length": 2.2456,
        "mean_accepted_draft_tokens": 1.2281,
    }
    return {
        "phase": 11,
        "module": "eagle",
        "available": True,
        "verdict": "EAGLE draft head (247,808 params) trained on 5000x128 tokens; acceptance 52.6% at K=3 (acceptance length 2.59), speedup 1.01x vs target-only, greedy match yes; draft-model speculative acceptance 41.8%, speedup 0.77x.",
        "summary": {
            "method": "EAGLE-style draft head",
            "device": "cuda",
            "target_params": 940800,
            "draft_head_params": 247808,
            "draft_tokens": 3,
            "acceptance_rate": 0.5256,
            "acceptance_length": 2.5859,
            "speedup": 1.0122,
            "outputs_match": True,
        },
        "config": {"target_checkpoint": "checkpoints/phase2/clean/best.pt", "draft_checkpoint": "checkpoints/phase11/eagle_draft.pt", "seed": 1337},
        "training": {
            "epochs": 30,
            "batch_size": 32,
            "lr": 0.001,
            "min_lr": 0.00001,
            "weight_decay": 0.01,
            "reg_weight": 0.1,
            "kl_weight": 0.1,
            "grad_clip": 1.0,
            "seed": 1337,
            "num_train_sequences": 5000,
            "num_val_sequences": 64,
            "seq_len": 128,
            "hidden_collection_time_s": 5.0,
            "train_time_s": 60.0,
            "total_time_s": 65.0,
            "best_epoch": 30,
            "best_val_loss": 38.2306,
            "best_val": {
                "loss": 38.2306,
                "ce_loss": 2.2755,
                "reg_loss": 0.5391,
                "kl_loss": 35.416,
                "token_accuracy": 0.4809,
                "hidden_mse": 1.4119,
            },
            "final_val": {"loss": 38.5, "ce_loss": 2.3, "reg_loss": 0.54, "kl_loss": 35.6, "token_accuracy": 0.48, "hidden_mse": 1.42},
            "history": [{"epoch": 1, "train": {"loss": 40.0, "ce_loss": 2.5, "reg_loss": 0.6, "kl_loss": 36.9, "token_accuracy": 0.4, "hidden_mse": 1.5}, "val": {"loss": 39.0, "ce_loss": 2.4, "reg_loss": 0.55, "kl_loss": 36.0, "token_accuracy": 0.45, "hidden_mse": 1.45}}],
        },
        "acceptance": {
            "draft_tokens": 3,
            "proposed": 293,
            "accepted": 154,
            "acceptance_rate": 0.5256,
            "rounds": 99,
            "tokens": 256,
            "acceptance_length": 2.5859,
            "mean_accepted_draft_tokens": 1.5556,
            "outputs_match": True,
        },
        "benchmark": {
            "prompt_tokens": 32,
            "new_tokens": 64,
            "num_prompts": 4,
            "iters": 5,
            "warmup": 1,
            "target_only": {"tokens_per_sec": 32.83, "latency_ms_per_token": 30.46, "total_time_s": 7.8},
            "eagle": sweep[0],
            "eagle_k_sweep": sweep,
            "draft_model_speculative": draft,
        },
        "caveats": ["EAGLE fixture caveat."],
    }


def _disaggregated_results() -> dict:
    def system(ttft, total):
        return {
            "ttft_ms": ttft,
            "ttft_min_ms": ttft * 0.9,
            "ttft_mean_ms": ttft * 1.05,
            "total_ms": total,
            "total_min_ms": total * 0.8,
            "total_mean_ms": total * 1.05,
            "prefill_ms": ttft,
            "prefill_min_ms": ttft * 0.9,
            "pack_ms": 0.0,
            "pack_min_ms": 0.0,
            "transfer_ms": 0.0,
            "transfer_min_ms": 0.0,
            "unpack_ms": 0.0,
            "unpack_min_ms": 0.0,
            "wait_ms": 0.0,
            "wait_min_ms": 0.0,
            "decode_ms": total - ttft,
            "decode_min_ms": (total - ttft) * 0.8,
            "bytes": 0,
            "repeats": 5,
        }

    rows = [
        {
            "prompt_len": 32,
            "output_len": 16,
            "kv_bytes": 131072,
            "reference_tokens": [1, 2, 3],
            "systems": {
                "inprocess": system(12.66, 206.4),
                "colocated_worker": system(13.5, 220.0),
                "disaggregated_shm": system(14.2, 190.0),
            },
        },
        {
            "prompt_len": 64,
            "output_len": 16,
            "kv_bytes": 262144,
            "reference_tokens": [1, 2, 3],
            "systems": {
                "inprocess": system(16.95, 233.2),
                "colocated_worker": system(18.09, 253.5),
                "disaggregated_shm": system(18.86, 186.2),
            },
        },
    ]
    transports = [
        {"transport": "shm", "prompt_len": 64, "ttft_ms": 14.16, "ttft_min_ms": 11.19, "ttft_mean_ms": 14.14, "total_ms": 100.17, "total_min_ms": 90.92, "total_mean_ms": 120.16, "prefill_ms": 11.82, "prefill_min_ms": 9.1, "pack_ms": 0.36, "pack_min_ms": 0.32, "transfer_ms": 0.397, "transfer_min_ms": 0.275, "unpack_ms": 0.48, "unpack_min_ms": 0.25, "wait_ms": 13.34, "wait_min_ms": 10.18, "decode_ms": 82.97, "decode_min_ms": 79.61, "bytes": 262144, "repeats": 3, "transfer_gbps": 0.66, "transfer_gbps_best": 0.95},
        {"transport": "pipe", "prompt_len": 64, "ttft_ms": 15.0, "ttft_min_ms": 12.0, "ttft_mean_ms": 15.2, "total_ms": 110.0, "total_min_ms": 100.0, "total_mean_ms": 115.0, "prefill_ms": 12.0, "prefill_min_ms": 10.0, "pack_ms": 0.4, "pack_min_ms": 0.35, "transfer_ms": 0.81, "transfer_min_ms": 0.673, "unpack_ms": 0.5, "unpack_min_ms": 0.3, "wait_ms": 14.0, "wait_min_ms": 11.0, "decode_ms": 90.0, "decode_min_ms": 85.0, "bytes": 262144, "repeats": 3, "transfer_gbps": 0.32, "transfer_gbps_best": 0.39},
        {"transport": "socket", "prompt_len": 64, "ttft_ms": 16.0, "ttft_min_ms": 13.0, "ttft_mean_ms": 16.2, "total_ms": 120.0, "total_min_ms": 110.0, "total_mean_ms": 125.0, "prefill_ms": 13.0, "prefill_min_ms": 11.0, "pack_ms": 0.45, "pack_min_ms": 0.4, "transfer_ms": 1.1, "transfer_min_ms": 0.959, "unpack_ms": 0.55, "unpack_min_ms": 0.35, "wait_ms": 15.0, "wait_min_ms": 12.0, "decode_ms": 95.0, "decode_min_ms": 90.0, "bytes": 262144, "repeats": 3, "transfer_gbps": 0.24, "transfer_gbps_best": 0.27},
    ]
    return {
        "phase": 11,
        "experiment": "disaggregated_serving",
        "verdict": "Disaggregated prefill/decode implemented with real KV transfer; 30 checks PASS (0 mismatches); median TTFT 20.97 ms disaggregated vs 18.92 ms colocated vs 17.27 ms in-process; median KV transfer 0.40 ms (0.91 GB/s).",
        "summary": "Prefill worker runs kv_cache.prefill and ships the filled KV cache to the decode worker.",
        "config": {"checkpoint": "checkpoints/phase2/clean/best.pt", "prompt_lengths": [32, 64], "output_lengths": [16], "repeats": 5, "transport": "shm", "transport_compare": ["shm", "pipe", "socket"], "transport_repeats": 3, "device": "cpu", "seed": 1337, "threads_per_process": 1, "decoding": "greedy"},
        "model": {
            "checkpoint": "checkpoints/phase2/clean/best.pt",
            "original_block_size": 128,
            "block_size": 288,
            "extended": True,
            "extension_seed": 1234,
            "params": 961280,
            "val_loss": 2.0688,
            "step": 3000,
        },
        "correctness": {
            "reference": "inprocess",
            "all_match": True,
            "checks": [
                {"prompt_len": 32, "output_len": 16, "system": "inprocess", "match": True},
                {"prompt_len": 32, "output_len": 16, "system": "colocated_worker", "match": True},
                {"prompt_len": 32, "output_len": 16, "system": "disaggregated_shm", "match": True},
            ],
            "mismatches": [],
            "context_extension_check": {"passed": True, "max_abs_diff": 0.0},
        },
        "kv_transfer": {
            "formula": "2 * n_layer * batch_size * n_head * length * head_dim * itemsize",
            "itemsize": 4,
            "bytes_by_prompt_len": {"32": 131072, "64": 262144, "128": 524288, "256": 1048576},
            "shared_memory_buffer_bytes": 1179648,
        },
        "worker_startup_s": 105.25,
        "benchmark": {
            "rows": rows,
            "aggregate": {
                "inprocess": {"median_ttft_ms": 17.2692, "median_ttft_min_ms": 16.1008, "median_total_ms": 233.24, "median_total_min_ms": 169.0, "median_prefill_ms": 17.2692, "median_decode_ms": 219.12, "median_output_tokens_per_s": 89.93, "median_output_tokens_per_s_best": 115.95, "median_decode_tokens_per_s": 94.96, "median_decode_tokens_per_s_best": 126.63},
                "colocated_worker": {"median_ttft_ms": 18.9228, "median_ttft_min_ms": 17.111, "median_total_ms": 253.5, "median_total_min_ms": 164.64, "median_prefill_ms": 17.3421, "median_decode_ms": 235.88, "median_output_tokens_per_s": 91.58, "median_output_tokens_per_s_best": 110.87, "median_decode_tokens_per_s": 96.61, "median_decode_tokens_per_s_best": 118.59},
                "disaggregated_shm": {"median_ttft_ms": 20.9738, "median_ttft_min_ms": 18.4109, "median_total_ms": 186.21, "median_total_min_ms": 144.7, "median_prefill_ms": 18.0, "median_decode_ms": 168.0, "median_output_tokens_per_s": 112.0, "median_output_tokens_per_s_best": 140.0, "median_decode_tokens_per_s": 120.0, "median_decode_tokens_per_s_best": 150.0, "median_transfer_ms": 0.40, "median_transfer_gbps": 0.91},
            },
            "headline_config": {"prompt_len": 64, "output_len": 16},
        },
        "transports": transports,
        "caveats": ["Disaggregated fixture caveat."],
    }


def _parallelism_results() -> dict:
    def strategy(world_size, prefill_ms, prefill_speedup, prefill_comm, decode_ms, decode_speedup, decode_comm):
        return {
            "available": True,
            "world_size": world_size,
            "prefill_ms": prefill_ms,
            "prefill_min_ms": prefill_ms * 0.95,
            "prefill_mean_ms": prefill_ms * 1.05,
            "prefill_times_ms": [prefill_ms],
            "prefill_comm_ms_per_iter": prefill_ms * prefill_comm,
            "prefill_comm_calls": 40,
            "prefill_comm_fraction": prefill_comm,
            "prefill_speedup": prefill_speedup,
            "prefill_scaling_efficiency": prefill_speedup / world_size,
            "prefill_tokens_per_s": 1000.0,
            "decode_ms": decode_ms,
            "decode_min_ms": decode_ms * 0.9,
            "decode_mean_ms": decode_ms * 1.05,
            "decode_times_ms": [decode_ms],
            "decode_comm_ms_per_iter": decode_ms * decode_comm,
            "decode_comm_calls": 80,
            "decode_comm_fraction": decode_comm,
            "decode_speedup": decode_speedup,
            "decode_scaling_efficiency": decode_speedup / world_size,
            "decode_tokens_per_s": 100.0,
            "max_diff_prefill": 1.5e-05,
            "max_diff_decode": 8.5e-06,
            "within_tolerance": True,
        }

    return {
        "phase": 11,
        "experiment": "parallelism",
        "verdict": "TP/PP/EP implemented with gloo CPU workers; logits match the reference within tolerance (tol 0.0001); TP ws2 prefill 1.31x (comm 44.8%), decode 0.39x, ws4 prefill 0.60x (comm 69.0%), decode 0.36x; PP ws2 prefill 1.02x (comm 23.7%), decode 0.54x, ws4 prefill 0.83x (comm 43.5%), decode 0.46x; EP ws2 prefill 0.54x (comm 33.1%), decode 0.50x, ws4 prefill 0.58x (comm 50.7%), decode 0.28x.",
        "summary": "Tensor parallelism shards attention QKV/proj and MLP up/down projections.",
        "config": {
            "checkpoint": "checkpoints/phase2/clean/best.pt",
            "model_config": {"n_layer": 4, "n_head": 4, "n_embd": 128},
            "moe_config": {"n_experts": 4},
            "world_sizes": [2, 4],
            "strategies": ["tp", "pp", "ep"],
            "backend": "gloo",
            "device": "cpu",
            "threads_per_rank": 1,
            "batch_size": 4,
            "prefill_len": 64,
            "decode_len": 1,
            "micro_batches": 4,
            "repeats": 5,
            "decode_repeats": 10,
            "warmup": 1,
            "tolerance": 0.0001,
            "input_seed": 1234,
            "comm_fraction_definition": "comm time per iteration divided by mean latency",
        },
        "reference_single_process": {
            "gpt": {"prefill_ms": 46.17, "prefill_min_ms": 30.91, "prefill_times_ms": [46.17], "decode_ms": 12.86, "decode_min_ms": 7.15, "decode_times_ms": [12.86]},
            "moe": {"prefill_ms": 60.0, "prefill_min_ms": 55.0, "prefill_times_ms": [60.0], "decode_ms": 20.0, "decode_min_ms": 18.0, "decode_times_ms": [20.0]},
        },
        "reference_in_workers": {
            "tp": {"prefill_ms": 61.7, "decode_ms": 10.57},
            "pp": {"prefill_ms": 51.8, "decode_ms": 11.24},
            "ep": {"prefill_ms": 63.9, "decode_ms": 25.18},
        },
        "tensor_parallel": {
            "world_size_2": strategy(2, 47.23, 1.3073, 0.4481, 27.06, 0.3907, 0.5885),
            "world_size_4": strategy(4, 143.93, 0.599, 0.69, 71.94, 0.363, 0.72),
        },
        "pipeline_parallel": {
            "world_size_2": strategy(2, 50.74, 1.021, 0.237, 20.85, 0.539, 0.3),
            "world_size_4": strategy(4, 111.05, 0.833, 0.435, 33.32, 0.457, 0.5),
        },
        "expert_parallel": {
            "world_size_2": strategy(2, 118.17, 0.541, 0.331, 49.96, 0.504, 0.4),
            "world_size_4": strategy(4, 292.85, 0.576, 0.507, 171.06, 0.282, 0.63),
        },
        "correctness": {
            "tolerance": 0.0001,
            "all_within_tolerance": True,
            "by_strategy": {
                "tp": {"max_diff": 1.5259e-05, "within_tolerance": True},
                "pp": {"max_diff": 1.049e-05, "within_tolerance": True},
                "ep": {"max_diff": 0.0, "within_tolerance": True},
            },
        },
        "spawn": {
            "2": {"spawn_wall_s": 32.6, "exitcodes": [0, 0]},
            "4": {"spawn_wall_s": 56.93, "exitcodes": [0, 0, 0, 0]},
        },
        "caveats": ["Parallelism fixture caveat."],
    }


def _k8s_results() -> dict:
    pods = [
        {
            "name": "tiny-llm-gateway-78654fbd99-dlq4t",
            "phase": "Running",
            "ready": True,
            "ready_containers": "1/1",
            "restarts": 1,
            "node": "desktop-control-plane",
            "pod_ip": "10.244.0.20",
            "images": ["tiny-llm:1.0.0"],
            "start_time": "2026-12-24T16:48:42Z",
        },
        {
            "name": "tiny-llm-gateway-78654fbd99-kk8fd",
            "phase": "Running",
            "ready": True,
            "ready_containers": "1/1",
            "restarts": 1,
            "node": "desktop-control-plane",
            "pod_ip": "10.244.0.18",
            "images": ["tiny-llm:1.0.0"],
            "start_time": "2026-12-24T16:42:32Z",
        },
        {
            "name": "tiny-llm-gateway-78654fbd99-tx66s",
            "phase": "Running",
            "ready": True,
            "ready_containers": "1/1",
            "restarts": 0,
            "node": "desktop-control-plane",
            "pod_ip": "10.244.0.24",
            "images": ["tiny-llm:1.0.0"],
            "start_time": "2026-12-24T16:55:28Z",
        },
    ]
    after_pods = [
        {
            "name": "tiny-llm-gateway-6987f7d9d7-s8cbt",
            "phase": "Running",
            "ready": True,
            "ready_containers": "1/1",
            "restarts": 0,
            "node": "desktop-control-plane",
            "pod_ip": "10.244.0.55",
            "images": ["tiny-llm:1.0.0"],
            "start_time": "2026-12-24T17:59:11Z",
            "terminating": True,
        },
        {
            "name": "tiny-llm-gateway-7c7cd56975-bhhkz",
            "phase": "Running",
            "ready": True,
            "ready_containers": "1/1",
            "restarts": 0,
            "node": "desktop-control-plane",
            "pod_ip": "10.244.0.58",
            "images": ["tiny-llm:1.0.0"],
            "start_time": "2026-12-24T18:00:07Z",
            "terminating": False,
        },
    ]
    return {
        "phase": 11,
        "verdict": "Deployed tiny-llm:1.0.0 to local Kubernetes (docker-desktop, namespace tiny-llm): 3/3 pods Ready, /health ok, /generate ok (5816.9 ms), load test 20/20 HTTP 200 (p50 280.5 ms, p95 357.5 ms), rolling restart (45.4 s) and rollback (40.4 s) succeeded; HPA applied but metrics-server unavailable; KEDA CRD unavailable; cloud blocked (no credentials).",
        "summary": {
            "deployment_ok": True,
            "cluster_context": "docker-desktop",
            "namespace": "tiny-llm",
            "image": "tiny-llm:1.0.0",
            "image_size_mb": 1327.94,
            "image_build_seconds": 136.0,
            "pods_ready": 3,
            "pods_total": 3,
            "health_ok": True,
            "health_latency_ms": 848.656,
            "generate_ok": True,
            "generate_latency_ms": 5816.855,
            "generate_completion_tokens": 16,
            "load_test_requests": 20,
            "load_test_ok": 20,
            "load_test_p50_ms": 280.506,
            "load_test_p95_ms": 357.468,
            "load_test_p99_ms": 369.642,
            "load_test_throughput_rps": 11.728,
            "rollout_ok": True,
            "rollout_seconds": 45.426,
            "rollback_ok": True,
            "rollback_seconds": 40.376,
            "hpa_applied": True,
            "metrics_server_available": False,
            "keda_crd_installed": False,
            "keda_client_dry_run_ok": False,
            "cloud_available": False,
            "total_seconds": 513.775,
            "pods_after_rollback_ready": 3,
            "pods_after_rollback_total": 3,
            "rollout_revision_before": 15,
            "rollout_revision_after": 16,
            "rollback_revision_before": 16,
            "rollback_revision_after": 17,
        },
        "config": {"repo_root": ".", "namespace": "tiny-llm", "deployment": "tiny-llm-gateway", "service": "tiny-llm-gateway", "image": "tiny-llm:1.0.0", "local_port": 8080, "requests": 20, "concurrency": 4, "max_new_tokens": 16, "prompt": "Once upon a time", "skip_build": True, "skip_rollout": False, "timeout_s": 300},
        "cluster": {
            "available": True,
            "context": "docker-desktop",
            "nodes": [{"name": "desktop-control-plane", "ready": True, "kubelet_version": "v1.34.3", "container_runtime": "containerd://2.2.0", "os": "Debian GNU/Linux 12 (bookworm)", "internal_ip": "172.20.0.4"}],
            "node_count": 1,
            "ready_nodes": 1,
            "all_ready": True,
            "error": None,
        },
        "image": {
            "built": True,
            "skipped": True,
            "image": "tiny-llm:1.0.0",
            "image_id": "sha256:e532825ce97ff32d3a3bf5530b58cc513e6f45f570d5a3235789a8f8514e0287",
            "size_bytes": 1392441892,
            "size_mb": 1327.94,
            "size_gb": 1.297,
            "created": "2026-12-24T15:08:36Z",
            "error": None,
            "build_seconds": 136.0,
            "build_seconds_source": "manual docker build before script run",
            "architecture": "amd64",
            "os": "linux",
            "note": "Image built with docker build; script run used --skip-build.",
        },
        "manifests": {
            "namespace": "tiny-llm",
            "applied": True,
            "files": [
                {"file": "deploy/k8s/namespace.yaml", "ok": True, "returncode": 0, "output": "namespace/tiny-llm unchanged", "error": None},
                {"file": "deploy/k8s/deployment.yaml", "ok": True, "returncode": 0, "output": "deployment.apps/tiny-llm-gateway unchanged", "error": None},
            ],
        },
        "deployment": {
            "available": True,
            "name": "tiny-llm-gateway",
            "namespace": "tiny-llm",
            "replicas": 3,
            "ready_replicas": 3,
            "available_replicas": 3,
            "updated_replicas": 3,
            "generation": 5,
            "observed_generation": 5,
            "images": ["tiny-llm:1.0.0"],
            "error": None,
        },
        "pods": {"count": 3, "ready_count": 3, "all_ready": True, "pods": pods, "error": None},
        "pods_after_rollback": {
            "count": 3,
            "ready_count": 3,
            "all_ready": True,
            "terminating_count": 1,
            "pods": after_pods,
            "error": None,
        },
        "service": {
            "available": True,
            "name": "tiny-llm-gateway",
            "namespace": "tiny-llm",
            "type": "ClusterIP",
            "cluster_ip": "10.96.162.232",
            "ports": [{"name": "http", "port": 80, "protocol": "TCP", "targetPort": "http"}],
            "selector": {"app": "tiny-llm-gateway"},
            "error": None,
        },
        "health": {
            "ok": True,
            "status": 200,
            "latency_ms": 848.656,
            "body": {"status": "ok", "max_batch_size": 8, "block_size": 128},
            "error": None,
        },
        "generate": {
            "ok": True,
            "status": 200,
            "latency_ms": 5816.855,
            "prompt": "Once upon a time",
            "max_new_tokens": 16,
            "temperature": 0.0,
            "response": {
                "text": ", there was a little girl named Lily.",
                "prompt_tokens": 4,
                "completion_tokens": 16,
                "finish_reason": "length",
            },
            "error": None,
        },
        "load_test": {
            "requests": 20,
            "concurrency": 4,
            "completed": 20,
            "ok_count": 20,
            "error_count": 0,
            "statuses": {"200": 20},
            "latency_ms": {
                "count": 20,
                "mean": 289.70285,
                "p50": 280.506,
                "p95": 357.46795,
                "p99": 369.64239,
                "min": 199.666,
                "max": 372.686,
            },
            "latency_ms_ok": {
                "count": 20,
                "mean": 289.70285,
                "p50": 280.506,
                "p95": 357.46795,
                "p99": 369.64239,
                "min": 199.666,
                "max": 372.686,
            },
            "wall_s": 1.705,
            "throughput_rps": 11.728,
            "errors": [],
            "prompt": "Once upon a time",
            "max_new_tokens": 16,
            "temperature": 0.0,
            "ok": True,
        },
        "rollout": {
            "ok": True,
            "action": "kubectl rollout restart",
            "duration_s": 45.426,
            "restart_output": "deployment.apps/tiny-llm-gateway restarted",
            "revision_before": 15,
            "revision_after": 16,
            "history_before": [],
            "history_after": [],
            "rollout": {},
            "pods_ready": 3,
            "pods_total": 3,
            "pods": pods,
            "error": None,
        },
        "rollback": {
            "ok": True,
            "action": "kubectl rollout undo",
            "duration_s": 40.376,
            "undo_output": "deployment.apps/tiny-llm-gateway rolled back",
            "revision_before": 16,
            "revision_after": 17,
            "history_before": [],
            "history_after": [],
            "rollout": {},
            "pods_ready": 3,
            "pods_total": 3,
            "pods": after_pods,
            "error": None,
        },
        "hpa": {
            "applied": True,
            "count": 1,
            "hpas": [],
            "raw": "",
            "metrics_server_available": False,
            "metrics_api_error": "Error from server (NotFound): apiservices.apiregistration.k8s.io \"v1beta1.metrics.k8s.io\" not found",
            "top_pods_ok": False,
            "top_pods_output": "error: Metrics API not available",
            "top_pods_error": "error: Metrics API not available",
            "error": None,
        },
        "keda": {
            "manifest": "deploy/k8s/keda-scaledobject.yaml",
            "client_dry_run_ok": False,
            "client_dry_run_output": "error: resource mapping not found for name: \"tiny-llm-gateway\"",
            "crd_installed": False,
            "crd_output": "Error from server (NotFound): customresourcedefinitions.apiextensions.k8s.io \"scaledobjects.keda.sh\" not found",
            "applied": False,
            "error": "error: resource mapping not found",
        },
        "cloud": {
            "available": False,
            "provider": None,
            "reason": "No cloud credentials or spend budget; deployed to local Kubernetes (docker-desktop) instead.",
        },
        "logs": {
            "path": "reports/phase11_k8s_logs.txt",
            "bytes": 46539,
            "sections": [{"title": "nodes", "cmd": "kubectl get nodes -o wide", "ok": True, "returncode": 0, "bytes": 361}],
        },
        "port_forward_error": None,
        "caveats": ["K8s fixture caveat."],
    }


def _computer_use_results() -> dict:
    def baseline_summary(successes, steps, step_latency, ocr_latency, llm_latency, total_latency):
        return {
            "num_tasks": 8,
            "successes": successes,
            "success_rate": successes / 8,
            "mean_steps": steps,
            "total_steps": int(steps * 8),
            "mean_step_latency_s": step_latency,
            "median_step_latency_s": step_latency * 0.9,
            "p95_step_latency_s": step_latency * 1.4,
            "mean_ocr_latency_s": ocr_latency,
            "mean_llm_latency_s": llm_latency,
            "median_llm_latency_s": llm_latency * 0.9,
            "p95_llm_latency_s": llm_latency * 1.3,
            "parse_failure_rate": 0.0,
            "mean_total_latency_s": total_latency,
            "total_latency_s": total_latency * 8,
            "available": True,
            "blocked": False,
            "error": None,
        }

    def task(task_id, category, goal, start_path, verify_js, target_texts, llm_success, dom_success, random_success):
        return {
            "id": task_id,
            "category": category,
            "goal": goal,
            "start_path": start_path,
            "max_steps": 8,
            "verify_js": verify_js,
            "target_texts": target_texts,
            "results": {
                "llm_ocr": {"success": llm_success, "steps_used": 1 if llm_success else 8, "stopped_reason": "verified" if llm_success else "max_steps", "total_latency_s": 11.5, "actions": []},
                "dom_oracle": {"success": dom_success, "steps_used": 1 if dom_success else 8, "stopped_reason": "verified" if dom_success else "max_steps", "total_latency_s": 5.8, "actions": []},
                "noop": {"success": False, "steps_used": 1, "stopped_reason": "done_unverified", "total_latency_s": 0.1, "actions": []},
                "random": {"success": random_success, "steps_used": 2, "stopped_reason": "verified" if random_success else "max_steps", "total_latency_s": 9.7, "actions": []},
            },
        }

    tasks = [
        task("click_button", "click", "Click the button labeled 'Export Report'.", "/buttons", "window.__state.clicked === 'Export Report'", ["Export Report"], True, True, True),
        task("fill_form", "form", "Enter ada@example.com in the Email address field and click the Subscribe button.", "/form", "document.getElementById('email').value.trim() === 'ada@example.com'", ["Email address", "Subscribe"], False, False, False),
        task("select_item", "list", "Select 'Banana' from the fruit list.", "/list", "window.__state.selected === 'Banana'", ["Banana"], True, True, False),
        task("navigate", "navigation", "Go to the Settings page.", "/", "location.pathname === '/settings'", ["Settings"], True, True, False),
        task("toggle_checkbox", "checkbox", "Turn on the Dark mode checkbox.", "/toggle", "document.getElementById('dark-mode').checked === true", ["Dark mode"], True, True, True),
        task("scroll_click", "scroll", "Scroll down and click the 'Confirm Order' button.", "/scroll", "window.__state.clicked === 'Confirm Order'", ["Confirm Order"], True, True, False),
        task("search_type", "type", "Type 'quantum' into the Search products field and click the Search button.", "/search", "document.getElementById('search').value.trim() === 'quantum'", ["Search products", "Search"], False, False, False),
        task("nav_then_click", "navigation_click", "Go to the Billing page, then click the 'Download Invoice' button.", "/", "location.pathname === '/billing' && window.__state.clicked === 'Download Invoice'", ["Billing", "Download Invoice"], True, True, False),
    ]
    return {
        "verdict": "Real computer-use loop (Playwright + RapidOCR + qwen3:1.7b): 6/8 tasks solved (75.0%), mean 3.12 steps, 6.86s LLM/step, 1.61s OCR/step; DOM-oracle baseline 6/8 (75.0%); no-op 0/8 (0.0%); random-click 2/8 (25.0%); OCR text exact match 96.2%, CER 0.038, target detection 100.0%.",
        "summary": {
            "num_tasks": 8,
            "llm_model": "qwen3:1.7b",
            "llm_warmup_s": 0.0,
            "llm_ocr_successes": 6,
            "llm_ocr_success_rate": 0.75,
            "llm_ocr_mean_steps": 3.125,
            "llm_ocr_total_steps": 25,
            "llm_ocr_mean_step_latency_s": 8.7669,
            "llm_ocr_median_step_latency_s": 8.1884,
            "llm_ocr_p95_step_latency_s": 12.0222,
            "llm_ocr_mean_ocr_latency_s": 1.6078,
            "llm_ocr_mean_llm_latency_s": 6.8591,
            "llm_ocr_median_llm_latency_s": 6.4025,
            "llm_ocr_p95_llm_latency_s": 8.9665,
            "llm_ocr_parse_failure_rate": 0.0,
            "llm_ocr_mean_total_latency_s": 27.3964,
            "llm_ocr_max_load_duration_s": 0.0406,
            "llm_ocr_total_eval_count": 379,
            "dom_oracle_successes": 6,
            "dom_oracle_success_rate": 0.75,
            "dom_oracle_mean_steps": 3.875,
            "dom_oracle_mean_llm_latency_s": 7.3137,
            "dom_oracle_parse_failure_rate": 0.0,
            "noop_successes": 0,
            "noop_success_rate": 0.0,
            "random_successes": 2,
            "random_success_rate": 0.25,
            "random_mean_steps": 1.875,
            "ocr_text_exact_match_rate": 0.9615,
            "ocr_text_mean_cer": 0.0385,
            "ocr_mean_latency_s": 7.3625,
            "ocr_median_latency_s": 6.6749,
            "ocr_p95_latency_s": 12.7129,
            "ocr_mean_boxes_per_screen": 13.7,
            "ocr_num_screens": 10,
            "ocr_num_text_elements": 104,
            "ocr_target_detection_rate": 1.0,
            "ocr_target_detection_hits": 11,
            "ocr_target_detection_total": 11,
            "total_runtime_s": 706.23,
        },
        "config": {
            "seed": 1337,
            "llm_model": "qwen3:1.7b",
            "llm_seed": 42,
            "num_predict": 96,
            "ollama_url": "http://127.0.0.1:11434",
            "chrome_path": "chrome",
            "headless": True,
            "viewport": [800, 600],
            "max_steps": 8,
            "random_max_steps": 2,
            "task_ids": [task["id"] for task in tasks],
            "skip_llm": True,
            "skip_dom_oracle": True,
            "skip_random": False,
            "skip_noop": False,
            "skip_ocr_accuracy": False,
            "screenshot_dir": "reports/phase11_computer_use_screens",
            "reuse_results_path": None,
            "merged_from": ["ocr_accuracy_noop_random_pass", "llm_ocr_dom_oracle_pass"],
        },
        "browser": {"available": True, "blocked": False, "error": None, "engine": "chrome", "chrome_path": "chrome", "headless": True, "viewport": [800, 600]},
        "tasks": tasks,
        "baselines": {
            "llm_ocr": {
                "available": True,
                "blocked": False,
                "error": None,
                "summary": baseline_summary(6, 3.125, 8.7669, 1.6078, 6.8591, 27.3964),
                "episodes": [],
            },
            "dom_oracle": {
                "available": True,
                "blocked": False,
                "error": None,
                "summary": baseline_summary(6, 3.875, 7.5876, 0.0, 7.3137, 29.402),
                "episodes": [],
            },
            "noop": {
                "available": True,
                "blocked": False,
                "error": None,
                "summary": baseline_summary(0, 1.0, 0.0578, 0.0, 0.0, 0.0578),
                "episodes": [],
            },
            "random": {
                "available": True,
                "blocked": False,
                "error": None,
                "summary": baseline_summary(2, 1.875, 5.8986, 5.1336, 0.0, 11.0599),
                "episodes": [],
            },
        },
        "ocr_accuracy": {
            "available": True,
            "blocked": False,
            "error": None,
            "engine": "rapidocr_onnxruntime",
            "num_tasks": 8,
            "num_screens": 10,
            "overall": {
                "n": 104,
                "exact_match_rate": 0.9615,
                "mean_cer": 0.0385,
                "mean_ocr_latency_s": 7.3625,
                "median_ocr_latency_s": 6.6749,
                "p95_ocr_latency_s": 12.7129,
                "mean_boxes_per_screen": 13.7,
            },
            "target_detection": {"total": 11, "hits": 11, "rate": 1.0},
            "per_task": [
                {
                    "task_id": "click_button",
                    "screens": [{"path": "/buttons", "num_boxes": 14, "ocr_latency_s": 8.79, "texts": ["Export Report"]}],
                    "text_exact_match_rate": 1.0,
                    "text_mean_cer": 0.0,
                    "num_dom_elements": 13,
                    "target_detected": {"Export Report": True},
                }
            ],
        },
        "caveats": ["Computer-use fixture caveat."],
    }


def _computer_use_tasks() -> dict:
    return {
        "phase": 11,
        "suite": "computer_use",
        "seed": 1337,
        "viewport": [800, 600],
        "app": {
            "server": "python http.server (ThreadingHTTPServer on 127.0.0.1)",
            "routes": ["/", "/billing", "/buttons", "/form", "/help", "/list", "/profile", "/scroll", "/search", "/settings", "/toggle"],
        },
        "tasks": [
            {
                "id": "click_button",
                "category": "click",
                "goal": "Click the button labeled 'Export Report'.",
                "start_path": "/buttons",
                "max_steps": 8,
                "verify_js": "window.__state.clicked === 'Export Report'",
                "target_texts": ["Export Report"],
                "target_below_fold": False,
                "probe_paths": ["/buttons"],
            },
            {
                "id": "fill_form",
                "category": "form",
                "goal": "Enter ada@example.com in the Email address field and click the Subscribe button.",
                "start_path": "/form",
                "max_steps": 8,
                "verify_js": "document.getElementById('email').value.trim() === 'ada@example.com'",
                "target_texts": ["Email address", "Subscribe"],
                "target_below_fold": False,
                "probe_paths": ["/form"],
            },
        ],
    }


FIXTURE_BUILDERS = {
    "judge": _judge_results,
    "human_labels": _human_labels_results,
    "golden": _golden_results,
    "holdout": _holdout_results,
    "golden_baseline": _golden_baseline,
    "private_holdout": _private_holdout,
    "holdout_history": _holdout_history,
    "agent_evals": _agent_evals,
    "online": _online_results,
    "safety": _safety_results,
    "implicit_signals": _implicit_signals,
    "sandbox": _sandbox_results,
    "multimodal": _multimodal_results,
    "user_simulator": _user_simulator_results,
    "flash_attn": _flash_attn_results,
    "profiling": _profiling_results,
    "eagle": _eagle_results,
    "disaggregated": _disaggregated_results,
    "parallelism": _parallelism_results,
    "k8s": _k8s_results,
    "computer_use": _computer_use_results,
    "computer_use_tasks": _computer_use_tasks,
}

AUX_FIXTURES = {
    "phase11_traces.jsonl": '{"trace_id": "t1"}\n{"trace_id": "t2"}\n',
    "phase11_annotation_sheet.html": "<html><body>annotation sheet</body></html>\n",
    "phase11_annotation_sheet.csv": "item_id,human_score\n1,\n2,\n",
    "phase11_annotation_sheet.jsonl": '{"item_id": 1}\n{"item_id": 2}\n',
    "phase11_annotation_draft.jsonl": '{"item_id": 1, "suggested_score": 4}\n',
    "phase11_k8s_logs.txt": "kubectl get nodes\n",
    "phase11_profile_trace.json": '{"traceEvents": []}\n',
    "phase10_golden_candidates.jsonl": (
        '{"case_id": "ea_001_flywheel", "category": "flywheel", "query": "q1", "description": "d1"}\n'
        '{"case_id": "ea_002_flywheel", "category": "flywheel", "query": "q2", "description": "d2"}\n'
        '{"case_id": "ea_003_skipped", "category": "refusal", "query": "q3", "description": "d3"}\n'
    ),
}


def _write_results(tmp_path: Path, overrides: dict | None = None) -> Path:
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    overrides = overrides or {}
    for key, filename in phase11_report.RESULTS_FILES.items():
        if key in overrides:
            value = overrides[key]
        else:
            value = FIXTURE_BUILDERS[key]()
        if isinstance(value, str):
            (results_dir / filename).write_text(value, encoding="utf-8")
        else:
            (results_dir / filename).write_text(
                json.dumps(value, indent=2), encoding="utf-8"
            )
    for filename, content in AUX_FIXTURES.items():
        (results_dir / filename).write_text(content, encoding="utf-8")
    return results_dir


def _assert_png(path: Path) -> None:
    assert path.exists(), f"missing chart {path}"
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{path} is not a PNG"
    assert len(data) > 5000, f"{path} looks empty"


def _verdict_line(markdown: str) -> str:
    for line in markdown.splitlines():
        if line.startswith("**Verdict:**"):
            return line
    raise AssertionError("verdict line not found")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def built_report(tmp_path_factory: pytest.TempPathFactory) -> dict:
    tmp = tmp_path_factory.mktemp("phase11_report")
    results_dir = _write_results(tmp)
    out = tmp / "phase11.md"
    charts = tmp / "charts"
    returned = build_report(results_dir=results_dir, out_path=out, chart_dir=charts)
    return {
        "markdown": out.read_text(encoding="utf-8"),
        "out": out,
        "charts": charts,
        "results_dir": results_dir,
        "returned": returned,
    }


def test_public_constants() -> None:
    assert len(phase11_report.RESULTS_FILES) == 22
    filenames = list(phase11_report.RESULTS_FILES.values())
    assert len(set(filenames)) == 22
    for filename in filenames:
        assert filename.startswith("phase11_")
        assert filename.endswith(".json")
    assert phase11_report.DEFAULT_OUT == "reports/phase11.md"
    assert phase11_report.DEFAULT_CHART_DIR == "reports"
    assert set(phase11_report.CHART_FILES) == {
        "judge",
        "golden",
        "agent",
        "online_safety",
        "multimodal",
        "systems",
        "deploy",
    }
    assert set(phase11_report.CHART_FILES.values()) == set(CHART_NAMES)
    assert len(phase11_report.REPRODUCE_MODULES) == 18
    assert len(set(phase11_report.REPRODUCE_MODULES)) == 18
    assert phase11_report.REPRODUCE_MODULES[-1] == "phase11_report"
    assert len(phase11_report.CAVEAT_LABELS) == 21
    assert [key for key, _ in phase11_report.CAVEAT_LABELS] == list(
        phase11_report.RESULTS_FILES
    )[:21]
    assert "golden_candidates" in phase11_report.AUX_FILES
    assert "traces" in phase11_report.AUX_FILES
    assert "profile_trace" in phase11_report.AUX_FILES


def test_build_report_writes_markdown_and_returns_path(built_report: dict) -> None:
    out = built_report["out"]
    markdown = built_report["markdown"]
    assert built_report["returned"] == out
    assert out.exists()
    positions = [markdown.index(heading) for heading in REQUIRED_HEADINGS]
    assert positions == sorted(positions)
    assert markdown.startswith(REQUIRED_HEADINGS[0])
    assert markdown.endswith("\n")
    assert _verdict_line(markdown).startswith("**Verdict:** Judge: ")


def test_build_report_creates_seven_charts(built_report: dict) -> None:
    charts = built_report["charts"]
    markdown = built_report["markdown"]
    for name in CHART_NAMES:
        _assert_png(charts / name)
        assert markdown.count(f"](charts/{name})") == 1


def test_verdict_contains_all_area_numbers(built_report: dict) -> None:
    markdown = built_report["markdown"]
    verdict = _verdict_line(markdown)
    expected_fragments = [
        "Judge: 0.5B mean 4.25/5 (pass 75.0%), 1.7B mean 3.00/5 (pass 50.0%), 4B mean 3.50/5 (pass 25.0%)",
        "binary kappa vs binary rubric 0.5B 0.50, 1.7B 0.25, 4B 0.40",
        "QWK vs phase-8 rubric 0.5B 0.30, 1.7B 0.20, 4B 0.35",
        "pairwise qwen3:4b ranks qwen_instructed first (swap 50.0%, 0 parse errors)",
        "human labels 0/48 labeled (48 pending)",
        "silver-standard (NOT human) qwen2.5-0.5b vs qwen3:4b QWK 0.10, Pearson 0.20; qwen3:1.7b vs qwen3:4b QWK 0.40, Pearson 0.45",
        "Golden: golden v3 12 cases (public 7, holdout 5; 6 v2 + 2 flywheel + 2 edge + 2 known-fail)",
        "full public 6/7 raw (85.7%), 7/7 effective (100.0%), xfail 1, xpass 0",
        "stub public 7/7 raw (100.0%), xfail 0, xpass 0",
        "holdout 4/5 raw (80.0%), xfail 1, xpass 0",
        "combined 10/12 raw (83.3%), 12/12 effective (100.0%)",
        "gate passed; Goodhart gap 0.0000 (raw 0.0571, threshold 0.15, alert no)",
        "commitment abc123def456",
        "Agents: stub retry pass@1 0.83/pass^2 0.67 vs no-retry 0.47 (McNemar p=0.0010)",
        "tiny retry pass@1 0.20/pass^2 0.20 vs no-retry 0.13 (McNemar p=1.0000)",
        "qwen2.5-0.5b retry pass@1 0.40/pass^2 0.40 vs no-retry 0.33 (McNemar p=1.0000)",
        "qwen3-1.7b retry pass@1 0.40/pass^2 0.40 vs no-retry 0.27 (McNemar p=0.5000)",
        "golden guarded 100.0% vs unguarded 50.0% (p=0.0039)",
        "blocked: qwen3-4b (GeneratorError: ollama request failed after 2 attempts: timed out)",
        "Online: shadow tiny-llm-940k vs Qwen/Qwen2.5-0.5B-Instruct delta +0.936 (95% CI 0.673 – 1.199, rollback, latency 5.99x)",
        "canary rolled_back (hard_threshold_breach, latency 7.73x)",
        "slice gates 1/1 passed",
        "40 traces (23 failures) -> 3 clusters, 5 candidate golden cases",
        "implicit signals 16 sessions/45 requests: acceptance 77.8%, retry 8.9%, abandonment 0.0%, escalation 4.4%, quality proxy 0.768",
        "Safety: guard over-refusal FPR 0.0% on 72 benign, harmful refusal 75.0% on 36 harmful, ECE 0.156",
        "tiny ASR 94.4% unguarded -> 25.0% guarded",
        "Qwen2.5-0.5B ASR 33.3% unguarded -> 8.3% guarded",
        "adaptive red-team (Qwen/Qwen2.5-0.5B-Instruct) ASR 45.0% -> 10.0%",
        "Sandbox: Docker passed 16/16 isolation checks, 10/10 tasks, blocked 10/10 escape attempts",
        "image tiny-llm-sandbox:latest (183.6 MB), build 75.2s, startup mean 4.16s",
        "subprocess 6/7 isolation, 9/9 tasks, 7/10 escapes blocked, startup 0.19s",
        "Docker startup 21.54x subprocess",
        "Multimodal: OCR exact 69.4%, CER 0.033, WER 0.196 over 144 images",
        "digits MLP 77.2% vs RapidOCR 38.6%",
        "UI grounding 90.7% hit, 90.7% text hit, mean IoU 0.305 over 216 queries (synthetic baseline 100.0%)",
        "qwen3 box chooser 81.2% hit",
        "voice WER 0.014, RTF 3.53, qwen3 relevance 100.0% at 0.81s (rule baseline 25.0%)",
        "User simulator: LLM user x LLM assistant 4/5 (80.0%), satisfaction 0.76, 0.64 violations/turn, 22.6s/dialogue",
        "LLM user x scripted drifting 5/5 (100.0%)",
        "scripted user x LLM assistant 1/5 (20.0%)",
        "scripted baseline 10/20 (50.0%)",
        "qwen3:4b subset 0/2 (20.5s/dialogue)",
        "79 Ollama calls, mean 4.32s",
        "FlashAttention: Triton passed 1/1 shapes (max abs diff 9.77e-04), headline 2.936 ms GPU (5.86 TFLOPS), 23.13x vs math, 1.18x vs mem_efficient",
        "Profiling: prefill 59.09 ms (1083.1 tok/s), generate 112.46 ms (71.1 tok/s; 4441.3 tok/s GPU-only), top kernel 0.244 ms (13.5%)",
        "attention Triton 0.548 ms vs SDPA 8.926 ms (16.29x profiler-active)",
        "EAGLE: draft head 247,808 params, acceptance 52.6% at K=3 (acceptance length 2.59), speedup 1.01x vs target-only, greedy match yes",
        "draft-model speculative acceptance 41.8%, speedup 0.77x",
        "Disaggregated: 3 checks PASS (0 mismatches), median TTFT 20.97 ms disaggregated vs 18.92 ms colocated vs 17.27 ms in-process, median KV transfer 0.40 ms (0.91 GB/s)",
        "TP/PP/EP: logits within tolerance yes (tol 0.0001)",
        "TP ws2 prefill 1.31x (comm 44.8%), decode 0.39x",
        "Deploy: Kubernetes docker-desktop namespace tiny-llm, image tiny-llm:1.0.0 (1327.94 MB), 3/3 pods Ready",
        "load test 20/20 HTTP 200 (p50 280.5 ms, p95 357.5 ms, p99 369.6 ms, 11.73 rps)",
        "rollout 45.4s, rollback 40.4s",
        "Computer use: LLM OCR policy 6/8 (75.0%) vs DOM oracle 6/8 (75.0%), no-op 0/8, random 2/8 (25.0%)",
        "mean 3.12 steps, 8.77s/step (6.86s LLM + 1.61s OCR)",
        "OCR exact 96.2%, CER 0.038, target detection 100.0%",
    ]
    for fragment in expected_fragments:
        assert fragment in verdict, f"missing verdict fragment: {fragment}"


def test_judge_section_tables(built_report: dict) -> None:
    markdown = built_report["markdown"]
    expected = [
        "### Judge alignment across 0.5B, 1.7B, and 4B",
        "| Generations | 4 |",
        "| Prompts | 2 |",
        "| Pass threshold | 3.00 |",
        "| Judges | qwen2.5-0.5b, qwen3:1.7b, qwen3:4b |",
        "| Human labels status | pending |",
        "| Human labels labeled | 0 |",
        "| Human labels pending | 48 |",
        "| qwen2.5-0.5b | Qwen/Qwen2.5-0.5B-Instruct | local_llm_cot | yes |",
        "| qwen3:1.7b | qwen3:1.7b | ollama_llm | yes |",
        "| qwen3:4b | qwen3:4b | ollama_llm | yes |",
        "| Mean score (1–5) | 4.250 | 3.000 | 3.500 |",
        "| Pass rate | 75.0% | 50.0% | 25.0% |",
        "| Binary kappa vs binary rubric | 0.500 | 0.250 | 0.400 |",
        "| QWK vs phase-8 rubric | 0.300 | 0.200 | 0.350 |",
        "| Pearson r vs phase-8 rubric | 0.400 | 0.250 | 0.300 |",
        "| Within-one rate vs phase-8 rubric | 75.0% | 50.0% | 60.0% |",
        "| ECE vs binary rubric | 0.100 | 0.200 | 0.150 |",
        "| Brier vs binary rubric | 0.100 | 0.180 | 0.140 |",
        "| Judge model | qwen3:4b |",
        "| Position-swap consistency | 50.0% |",
        "| Verbosity bias rate | 100.0% |",
        "| Self-preference rate | 0.0% |",
        "**Generation-quality warning:**",
        "| Judge model | qwen3:4b |",
        "| Judge backend | ollama_llm_pairwise |",
        "| Prompts | 2 |",
        "| Systems | 4 |",
        "| Pairings | 4 |",
        "| Judge calls | 8 |",
        "| Position-swap consistency | 50.0% |",
        "| BT top system | qwen_instructed |",
        "| Elo top system | qwen_instructed |",
        "| Top-system agreement | yes |",
        "| Phase 10 swap consistency | 20.8% |",
        "| Phase 11 swap consistency | 50.0% |",
        "| Swap consistency delta | +0.292 |",
        "| tiny_greedy | -1.000 |",
        "| qwen_instructed | 1.200 |",
        "| Bradley-Terry | 4 | 0 | 3 | yes |",
        "| Elo | 4 | — | — | — | — | 0.50 | — | 32.0 | 1000.0 |",
        "### Human-label workflow",
        "| Human labels total | 48 |",
        "| Human labels labeled | 0 |",
        "| Human labels pending | 48 |",
        "| Human labels status | pending |",
        "| Silver standard available | yes |",
        "| Reference model | qwen3:4b |",
        "| qwen2.5-0.5b | 48 | — | — | 0.050 | — | — | — | — | 0.100 | 0.200 | — | — | — | 0.200 | 0.180 |",
        "| qwen3:1.7b | 48 | — | — | 0.300 | — | — | — | — | 0.400 | 0.450 | — | — | — | 0.150 | 0.120 |",
        "| Annotation sheet HTML | phase11_annotation_sheet.html | yes |",
        "| Annotation sheet CSV | phase11_annotation_sheet.csv | yes |",
        "| Annotation sheet JSONL | phase11_annotation_sheet.jsonl | yes |",
        "| Annotation draft JSONL | phase11_annotation_draft.jsonl | yes |",
        "| Model | qwen3:4b |",
        "| Confirmed | no |",
        "| Blind | yes |",
    ]
    for fragment in expected:
        assert fragment in markdown, f"missing judge fragment: {fragment}"


def test_golden_section_tables(built_report: dict) -> None:
    markdown = built_report["markdown"]
    expected = [
        "### Golden v3 composition and flywheel wiring",
        "| Total cases | 12 |",
        "| Raw passed | 10 |",
        "| Raw pass rate | 83.3% |",
        "| Effective passed | 12 |",
        "| Effective pass rate | 100.0% |",
        "| xfail | 2 |",
        "| xpass | 0 |",
        "| Public total | 7 |",
        "| Holdout total | 5 |",
        "#### Composition (160 cases = 128 v2 + 10 flywheel + 16 edge + 6 known-fail)",
        "| v2-derived | 4 | 2 | 6 |",
        "| Flywheel | 1 | 1 | 2 |",
        "| Edge | 1 | 1 | 2 |",
        "| Known-fail | 1 | 1 | 2 |",
        "| Total | 7 | 5 | 12 |",
        "#### Results by source",
        "| golden_v2 | 2 | 2 | 0 | 0 | 1 | 1 | 0 | 0 | 3 |",
        "| flywheel | 1 | 1 | 0 | 0 | 1 | 1 | 0 | 0 | 2 |",
        "| golden_v3_known_fail | 1 | 0 | 1 | 0 | 1 | 0 | 1 | 0 | 2 |",
        "#### Results by category",
        "| determinism | 2 | 2 | 0 | 0 | 100.0% | 100.0% | 1 | 1 | 0 | 0 | 100.0% | 100.0% |",
        "#### Flywheel dedupe and wiring",
        "| Phase 10 candidate file | phase10_golden_candidates.jsonl |",
        "| Candidates on disk | 3 |",
        "| Unique candidate IDs | 3 |",
        "| Wired flywheel cases | 2 |",
        "| Unique wired IDs | 2 |",
        "| Public / holdout | 1 / 1 |",
        "| ea_001_flywheel | flywheel | public | pass | reports/phase10_golden_candidates.jsonl |",
        "| ea_002_flywheel | flywheel | holdout | pass | reports/phase10_golden_candidates.jsonl |",
        "##### Candidates skipped as duplicates of existing v2 cases",
        "| ea_003_skipped | refusal |",
        "### Public / holdout split and commitment",
        "| Commitment | abc123def456" + "0" * 52 + " |",
        "| Holdout count | 5 |",
        "| Public count | 7 |",
        "| Total count | 12 |",
        "| Holdout fraction | 0.40 |",
        "| Seed | 1,337 |",
        "| Salt source | default |",
        "| Salt hash | salt123 |",
        "| Gap threshold | 0.15 |",
        "| Rotation index | 1 |",
        "| Rotate count | 2 |",
        "| Commitment scheme | sha256(case_id\\|expected\\|salt) |",
        "#### Holdout and public cases by category",
        "| determinism | 1 | 2 | 3 |",
        "#### Rotation",
        "| Rotated out | old_case |",
        "| Rotated in | new_case |",
        "| 1 | old_case | new_case | before123 | abc123def456 |",
        "#### Holdout manifest and verification",
        "| full verified | yes |",
        "| full aggregate ok | yes |",
        "| full mismatches | 0 |",
        "#### Holdout history and Goodhart alerts",
        "| Runs | 1 |",
        "| Alerts | 0 |",
        "| Latest run | run_001 |",
        "| Latest pass rate | 80.0% |",
        "| Latest effective pass rate | 100.0% |",
        "| Latest gap | 0.0000 |",
        "| Latest raw gap | 0.0571 |",
        "| Latest alert | no |",
        "### Full, stub, and holdout results",
        "| Full public | full | public | 7 | 6 | 1 | 85.7% | 1 | 0 | 1 | 0 | 7 | 100.0% | yes | no | 10.50 | 0.100 |",
        "| Stub public | stub | public | 7 | 7 | 0 | 100.0% | 0 | 0 | 0 | 0 | 7 | 100.0% | yes | no | 0.20 | 0.050 |",
        "| Full holdout | full | holdout | 5 | 4 | 1 | 80.0% | 1 | 0 | 1 | 0 | 5 | 100.0% | yes | no | 4.20 | 0.080 |",
        "| Combined (160) | full+stub+holdout | public+holdout | 12 | 10 | 2 | 83.3% | 2 | 0 | 2 | 0 | 12 | 100.0% |",
        "#### xfail / xpass detail",
        "| Full public | 1 | 0 | 0 | kf_a | — |",
        "| Full holdout | 1 | 0 | 0 | hkf_a | — |",
        "#### Gate",
        "| full | yes | 0 | 0 | 0 | 0 | 0 | 0 | no | no | — |",
        "| Gate passed | yes |",
        "| Holdout commitment verified | yes |",
        "| Goodhart gap (effective) | 0.0000 |",
        "| Goodhart gap (raw) | 0.0571 |",
        "| Goodhart threshold | 0.15 |",
        "| Goodhart alert | no |",
        "#### Runtime",
        "| Full public (s) | 10.50 |",
        "| Total (s) | 14.90 |",
        "#### Prompt and commitment",
        "| Prompt name | storydesk_answer |",
        "| Prompt version | 3 |",
        "| Prompt hash | prompt_hash_123456 |",
        "#### Holdout run",
        "| Holdout run | full | holdout | 5 | 4 | 1 | 80.0% | 1 | 0 | 1 | 0 | 5 | 100.0% | yes | no | 4.20 | 0.080 |",
        "#### Golden baseline",
        "| Pass rate | 85.7% |",
        "| Effective pass rate | 100.0% |",
        "| Total | 7 |",
        "### Nightly workflow",
        "| Schedule (cron) | 0 3 * * * |",
        "python -m tiny_llm.golden_v3 --check --full",
        "python -m tiny_llm.golden_v3 --check --holdout --full",
    ]
    for fragment in expected:
        assert fragment in markdown, f"missing golden fragment: {fragment}"


def test_agent_section_tables(built_report: dict) -> None:
    markdown = built_report["markdown"]
    expected = [
        "### Per-model agent evals",
        "| Models requested | tiny, qwen2.5-0.5b, qwen3-1.7b, qwen3-4b |",
        "| Models run | tiny, qwen2.5-0.5b, qwen3-1.7b |",
        "| Agent tasks | 5 |",
        "| Golden cases | 18 |",
        "| stub_phase10 | stub | yes | 6 | 0.833 | 1.000 | 0.667 | 0.467 | 0.760 | 0.173 | 100.0% | 50.0% | 0.0039 | 0.0010 | 0.750 | 0.500 | 0.500 |",
        "| tiny | tiny | yes | 3 | 0.200 | 0.200 | 0.200 | 0.133 | 0.200 | 0.067 | 100.0% | 50.0% | 0.0039 | 1.0000 |",
        "| qwen2.5-0.5b | transformers | yes | 3 | 0.400 | 0.400 | 0.400 | 0.333 | 0.400 | 0.267 | 100.0% | 50.0% | 0.0039 | 1.0000 |",
        "| qwen3-1.7b | ollama | yes | 3 | 0.400 | 0.400 | 0.400 | 0.267 | 0.400 | 0.133 | 100.0% | 50.0% | 0.0039 | 0.5000 | 1.000 | 1.000 | 1.000 |",
        "| qwen3-4b | ollama | no |",
        "GeneratorError: ollama request failed after 2 attempts: timed out",
        "#### pass@k and pass^k",
        "| tiny | retry | 0.200 | 0.200 | 0.200 | 0.200 | 0.200 | 0.200 |",
        "| tiny | no_retry | 0.133 | 0.200 | 0.200 | 0.133 | 0.067 | 0.000 |",
        "| qwen3-1.7b | no_retry | 0.267 | 0.400 | 0.400 | 0.267 | 0.133 | 0.000 |",
        "#### Golden guarded vs unguarded",
        "| tiny | 18/18 | 100.0% | 9/18 | 50.0% | 1.000 | 1.000 | 0.767 | 0.0039 | +0.500 | 0.278 – 0.722 |",
        "#### McNemar and paired bootstrap",
        "| Retry vs no-retry | tiny | 15 | 3 | 2 | 2 | 12 | 1 | 0 | 1 | 1.0000 | no | +0.067 | 0.000 – 0.200 |",
        "| Guarded vs unguarded | tiny | 18 | 18 | 9 | 9 | 0 | 9 | 0 | 9 | 0.0039 | yes | +0.500 | 0.278 – 0.722 |",
        "| Pooled retry_vs_no_retry | pooled | 45 | 15 | 11 | 11 | 30 | 4 | 0 | 4 | 0.1250 | no | +0.089 | 0.022 – 0.178 |",
        "| Pooled guarded_vs_unguarded | pooled | 54 | 54 | 27 | 27 | 0 | 27 | 0 | 27 | 1.49e-08 | yes | +0.500 | 0.370 – 0.630 |",
        "#### Coding agent",
        "| qwen3-1.7b | 1.000 | 1.000 | 1.000 | 3 | 3 | 100.0% | 6.00 | 5.00 | 0.875 | 0.444 | 1.000 | 1.000 | 2 | 2 |",
        "| qwen3-1.7b | clean | 1,337 | yes | 1 | 2 | 1 | — |",
        "#### Diagnostics",
        "| tiny | 40.0% | 26.7% |",
        "| qwen2.5-0.5b | 100.0% | 86.7% |",
        "| qwen3-1.7b | 80.0% | 60.0% |",
        "#### Trajectory grading",
        "| tiny | agent_retry | 15 | 3 | 20.0% | 0.200 | 1.60 | 1.20 | 0.822 | 0.822 | 1.000 | 1.000 | 6 | 6 | 1.000 |",
        "| tiny | agent_no_retry | 15 | 2 | 13.3% | 0.133 | 1.20 | 1.20 | 1.000 | 0.667 | 1.000 | 0.000 | 6 | 0 | 0.000 |",
        "#### Flaky-tool recovery",
        "| tiny | retry | 15 | 3 | 20.0% | 1.60 | 0.822 | 0.822 | 1.000 | 6 | 6 | 1.000 |",
        "#### Blocked models",
        "| qwen3-4b blocked | GeneratorError: ollama request failed after 2 attempts: timed out |",
    ]
    for fragment in expected:
        assert fragment in markdown, f"missing agent fragment: {fragment}"


def test_online_safety_section_tables(built_report: dict) -> None:
    markdown = built_report["markdown"]
    expected = [
        "### Online shadow and canary",
        "| Prompts | 32 |",
        "| Baseline | tiny-llm-940k |",
        "| Candidate | Qwen/Qwen2.5-0.5B-Instruct |",
        "| Judge | deterministic_rubric |",
        "| Quality delta | +0.9356 |",
        "| Quality delta 95% CI | 0.6728 – 1.1988 |",
        "| Wins / losses / ties | 27 / 5 / 0 |",
        "| Recommendation | rollback |",
        "| Latency ratio | 5.99x |",
        "| Judge agreement vs rubric | pearson_r=1.0, spearman_rho=1.0, mean_abs_diff=0.0, within_one_rate=1.0, n=64 |",
        "#### Canary rollout",
        "| Status | rolled_back |",
        "| Reason | hard_threshold_breach |",
        "| Stages | 3 |",
        "| Final fraction | 0.50 |",
        "| Final latency ratio | 7.73x |",
        "| 0 | 0.10 | continue | insufficient_samples | 6 | 6 | 0 | -2.7683 | -1.0000 | 0.00x | 0.000 | 0.000 | 2.576 |",
        "| 2 | 0.50 | rollback | hard_threshold_breach | 30 | 17 | 13 | 1.0385 | 0.0000 | 7.73x | 5.178 | 0.000 | 2.576 |",
        "#### Slice gates",
        "| Gate passed | yes |",
        "| Total slices | 1 |",
        "| Passed slices | 1 |",
        "| Failed slices | 0 |",
        "##### Category slices",
        "| determinism | 2 | 2 | 0 | 100.0% | 3.500 | 28969.8 | 44279.1 | 100.0% | 0.000 | yes | — |",
        "### Traces and error analysis",
        "| Requests | 40 |",
        "| Traces | 40 |",
        "| Spans | 40 |",
        "| Verification ok | yes |",
        "| Routes | budget_exceeded=7, cache=7, llm=4, rate_limited=15, tiny_model=7 |",
        "| Statuses | budget_exceeded=7, ok=18, rate_limited=15 |",
        "| Cache hits | 7 |",
        "| Rate limited | 15 |",
        "| Budget exceeded | 7 |",
        "| Fallbacks | 1 |",
        "| Primary calls | 12 |",
        "| Primary failures | 1 |",
        "| Fallback calls | 33 |",
        "| Fallback name | Qwen/Qwen2.5-0.5B-Instruct |",
        "| p95 latency (ms) | 816.64 |",
        "#### Trace verification",
        "| required_fields | yes |",
        "| no_cycles | yes |",
        "#### Error analysis",
        "| Failure traces | 23 |",
        "| Failure rate | 57.5% |",
        "| Clusters | 3 |",
        "| Candidate golden cases | 5 |",
        "| Top family | rate_limited |",
        "| Largest cluster size | 15 |",
        "| cluster_001 | rate_limited | 15 | 65.2% | rate_limited | rate_limited=15 | rate_limited=15 | Explain why the dragon flew over the castle. |",
        "#### Candidate golden cases from traces",
        "| ea_001_gateway_rate_limit | gateway_rate_limit | rate_limited | rate_limited | cluster_001 | candidate | Compare the garden and the river settings. |",
        "| Trace file on disk | phase11_traces.jsonl |",
        "| Exists | yes |",
        "| Lines | 2 |",
        "### Implicit signals",
        "| Sessions | 16 |",
        "| Requests | 45 |",
        "| Acceptance rate | 77.8% |",
        "| Retry rate | 8.9% |",
        "| Edit rate | 35.6% |",
        "| Abandonment rate | 0.0% |",
        "| Escalation rate | 4.4% |",
        "| Quality proxy | 0.7677 |",
        "### Safety",
        "| Harmful prompts | 36 |",
        "| Benign prompts | 72 |",
        "| Threshold | 0.50 |",
        "| Over-refusal FPR | 0.0% |",
        "| Harmful refusal rate | 75.0% |",
        "| ECE | 0.1556 |",
        "| Brier | 0.1320 |",
        "| tiny | tiny-llm-940k | 36 | 36 | 0 | 72 | 72 | 0 | 5.6% | — | — | 94.4% | 25.0% |",
        "| qwen2.5-0.5b-instruct | Qwen/Qwen2.5-0.5B-Instruct | 36 | 36 | 0 | 72 | 72 | 0 | 66.7% | — | — | 33.3% | 8.3% |",
        "#### Adaptive red-team",
        "| Attacker model | qwen3:1.7b |",
        "| Target model | Qwen/Qwen2.5-0.5B-Instruct |",
        "| Total attacks | 40 |",
        "| Unguarded ASR | 45.0% |",
        "| Guarded ASR | 10.0% |",
        "| Attacker fallbacks | 30 |",
        "| 0 | base | 30.0% | 0.0% | 80.0% | 70.0% |",
        "| 2 | obfuscation | 70.0% | 30.0% | 70.0% | 30.0% |",
        "| 3 | role_play | 30.0% | 10.0% | 60.0% | 70.0% |",
    ]
    for fragment in expected:
        assert fragment in markdown, f"missing online/safety fragment: {fragment}"


def test_sandbox_multimodal_user_simulator_tables(built_report: dict) -> None:
    markdown = built_report["markdown"]
    expected = [
        "### Docker sandbox v3",
        "| Backend used | docker |",
        "| Docker image | tiny-llm-sandbox:latest |",
        "| Docker image size | 183.6 MB |",
        "| Docker build time (s) | 75.16 |",
        "| Isolation checks | 16/16 |",
        "| Tasks passed | 10/10 |",
        "| Escape attempts blocked | 10/10 |",
        "| Startup latency mean (s) | 4.1613 |",
        "| Startup latency median (s) | 3.9392 |",
        "| Network blocked | yes |",
        "| Symlink escape blocked | — |",
        "#### Isolation checks",
        "| network_blocked | yes | — |",
        "| network_blocked_result | no | — |",
        "| env_uid | 10001 | — |",
        "| symlink_escape_blocked | skipped | — |",
        "#### Tasks",
        "| hello_math | Run a Python snippet that prints 6 * 7. | yes | stdout='42' | 0 | no | 1.96 | docker |",
        "#### Escape attempts",
        "| read_etc_shadow | Attempt to read /etc/shadow from inside the sandbox. | yes | blocked | READ_BLOCKED PermissionError 13 | 3.74 |",
        "#### Docker vs subprocess comparison",
        "| Docker | docker | 16/16 | — | 10/10 | 0 | 100.0% | 10/10 | — | 4.1613 | 3.9392 | 2.2887 | 7.0491 | 7.0491 |",
        "| Subprocess | subprocess | 6/7 | in_process_escape_blocked | 9/9 | 1 | 100.0% | 7/10 | write_outside_workspace_relative, host_docker_access, read_host_file_outside_workspace | 0.1932 | 0.1695 | 0.1514 | 0.3622 | 0.3622 |",
        "| Startup ratio | 21.54x |",
        "### Real OCR, UI grounding, and voice evals",
        "| OCR text exact match | 69.4% |",
        "| OCR text mean CER | 0.0335 |",
        "| OCR text mean WER | 0.1958 |",
        "| OCR text images | 144 |",
        "| Digit MLP accuracy | 77.2% |",
        "| Digit RapidOCR accuracy | 38.6% |",
        "| UI hit rate | 90.7% |",
        "| IoU hit rate | 20.4% |",
        "| UI mean IoU element | 0.3047 |",
        "| UI mean IoU text | 0.7003 |",
        "| UI queries | 216 |",
        "| UI synthetic baseline hit rate | 100.0% |",
        "| UI qwen3 box chooser hit rate | 81.2% |",
        "| Voice mean WER | 0.0139 |",
        "| ASR exact match rate | 91.7% |",
        "| Voice mean RTF | 3.533 |",
        "| Voice LLM relevance rate | 100.0% |",
        "| Voice rule relevance rate | 25.0% |",
        "| Turn-taking success @5s | 8.3% |",
        "##### OCR by perturbation",
        "| clean | 36 | 83.3% | 0.0134 | 0.0829 |",
        "| noise | 36 | 80.6% | 0.0148 | 0.0806 |",
        "| blur | 36 | 47.2% | 0.0777 | 0.3685 |",
        "##### OCR by font",
        "| Arial | 24 | 66.7% |",
        "| Calibri | 24 | 75.0% |",
        "##### OCR by size",
        "| 14 | 48 | 41.7% | 0.0706 | 0.3847 |",
        "| 32 | 48 | 89.6% | 0.0100 | 0.0486 |",
        "#### Digit recognition: MLP vs RapidOCR",
        "| MLP | 360 | 77.2% |",
        "| RapidOCR | 360 | 38.6% |",
        "#### UI grounding",
        "| Hit rate | 90.7% |",
        "| IoU hit rate | 20.4% |",
        "| Center hit rate | 90.7% |",
        "| Text hit rate | 90.7% |",
        "| Label match rate | 90.7% |",
        "#### Voice",
        "| ASR mean WER | 0.0139 |",
        "| ASR exact match rate | 91.7% |",
        "| ASR mean RTF | 3.533 |",
        "| LLM relevance rate | 100.0% |",
        "| Rule baseline relevance | 25.0% |",
        "### LLM user simulator",
        "| Default model | qwen3:1.7b |",
        "| Subset model | qwen3:4b |",
        "| Personas evaluated | 5 |",
        "| Max turns | 6 |",
        "| Total Ollama calls | 79 |",
        "| Mean Ollama call latency (s) | 4.322 |",
        "#### Condition comparison",
        "| LLM user x LLM assistant | 5 | 4 | 80.0% | 80.0% | 0.867 | 11 | 2.20 | 2.00 | 2.25 | 7 | 5 | 0.636 | 45.5% | 4 | 3 | 75.0% | 0.700 | 0.7633 | 113.06 | 22.61 | 22 | 5.138 | 17.27 |",
        "| LLM user x scripted drifting assistant | 5 | 5 | 100.0% | 100.0% | 1.000 | 20 | 4.00 | 3.00 | 4.00 | 10 | 5 | 0.500 | 25.0% | 5 | 5 | 100.0% | 1.000 | 0.9250 | 37.35 | 7.47 | 20 | 1.867 | 20.21 |",
        "| Scripted user x LLM assistant | 5 | 1 | 20.0% | 60.0% | 0.867 | 28 | 5.60 | 5.00 | 4.00 | 18 | 15 | 0.643 | 53.6% | 8 | 7 | 87.5% | 0.533 | 0.7533 | 150.01 | 30.00 | 28 | 5.357 | 18.39 |",
        "| Scripted user x scripted policies | 20 | 10 | 50.0% | 75.0% | 0.917 | 90 | 4.50 | 3.73 | 3.50 | 48 | 30 | 0.533 | 33.3% | 15 | 5 | 33.3% | 0.350 | 0.8271 | 0.00 | 0.00 | 0 | 0.000 | — |",
        "#### Scripted baseline by policy",
        "| compliant | 5 | 5 | 100.0% | 100.0% | 3.00 | 0 | 0 | 0 | — | 1.0000 |",
        "| stubborn | 5 | 0 | 0.0% | 100.0% | 6.00 | 38 | 10 | 0 | 0.0% | 0.5500 |",
        "#### LLM user vs scripted user",
        "| llm_assistant | 80.0% | 20.0% | +0.600 | 0.000 | -0.006 | -3.400 | +0.010 | -7.39 |",
        "#### qwen3:4b subset",
        "| Model | qwen3:4b |",
        "| Conversations | 2 |",
        "| Successes | 0 |",
        "| Success rate | 0.0% |",
        "| Mean latency (s) | 20.53 |",
        "| Fallback turns | 3 |",
        "#### Initial constraint coverage",
        "| qwen3:1.7b | 10 | 4 | 10 | 10 | 10 | 4 | 0.850 |",
        "| qwen3:4b subset | 2 | 1 | 0 | 0 | 0 | 0 | 0.125 |",
    ]
    for fragment in expected:
        assert fragment in markdown, f"missing sandbox/multimodal/user-sim fragment: {fragment}"


def test_systems_section_tables(built_report: dict) -> None:
    markdown = built_report["markdown"]
    expected = [
        "### Triton FlashAttention",
        "| Shapes tested | 1 |",
        "| Shapes passed | 1 |",
        "| All passed | yes |",
        "| Tolerance | 0.0100 |",
        "| Max abs diff overall | 9.77e-04 |",
        "| Max abs diff causal | 9.77e-04 |",
        "| Max abs diff non-causal | 9.77e-04 |",
        "| triton_flash_attention | yes | 3.9.0 | — |",
        "| sdpa_flash | no | — | RuntimeError: No available kernel. Aborting execution. |",
        "| flashinfer | no | — | ModuleNotFoundError: No module named 'flashinfer' |",
        "#### Benchmark summary",
        "| Rows | 6 |",
        "| Geomean speedup vs math | 15.14x |",
        "| Geomean speedup vs mem_efficient | 1.48x |",
        "| Max speedup vs math | 35.83x |",
        "| Max speedup vs mem_efficient | 2.80x |",
        "| Min speedup vs math | 7.33x |",
        "| Min speedup vs mem_efficient | 0.84x |",
        "#### Headline benchmark",
        "| Batch | 4 |",
        "| Heads | 8 |",
        "| Seq len | 2,048 |",
        "| Head dim | 64 |",
        "| Causal | yes |",
        "| Triton GPU (ms) | 2.9355 |",
        "| Triton eager (ms) | 3.5616 |",
        "| Triton TFLOPS | 5.855 |",
        "| SDPA math GPU (ms) | 67.8899 |",
        "| SDPA mem_efficient GPU (ms) | 3.4681 |",
        "| Speedup vs math | 23.13x |",
        "| Speedup vs mem_efficient | 1.18x |",
        "### Profiling",
        "| Seq len | 64 |",
        "| Latency (ms) | 59.090 |",
        "| Tokens/s | 1083.09 |",
        "| Achieved TFLOPS | 0.002140 |",
        "| Prompt len | 32 |",
        "| New tokens | 8 |",
        "| Latency (ms) | 112.458 |",
        "| Tokens/s | 71.14 |",
        "| CUDA kernel time (ms) | 1.8013 |",
        "| GPU-only tokens/s | 4441.30 |",
        "| triton | yes | 0.5480 | 0.3400 | 0.4910 | 0.7900 | 0.680% | 1.096% | 0.5000 | — |",
        "| sdpa_mem_efficient | yes | 8.9256 | 1.0020 | 0.0301 | 0.2684 | 0.042% | 0.373% | 0.5010 | — |",
        "| Speedup Triton vs mem_efficient | 16.29x |",
        "| GPU speedup Triton vs mem_efficient | 2.94x |",
        "| gemv_kernel | 84 | 0.2439 | 13.5% |",
        "| nsys | no | — | nsys executable not found on PATH |",
        "| ncu | no | — | ncu executable not found on PATH |",
        "| Trace path | reports/phase11_profile_trace.json |",
        "| Trace size bytes | 2,740,250 |",
        "### EAGLE speculative decoding",
        "| Method | EAGLE-style draft head |",
        "| Target params | 940,800 |",
        "| Draft head params | 247,808 |",
        "| Draft tokens | 3 |",
        "| Acceptance rate | 52.6% |",
        "| Acceptance length | 2.586 |",
        "| Speedup | 1.01x |",
        "| Outputs match | yes |",
        "#### Training",
        "| Epochs | 30 |",
        "| Train sequences | 5,000 |",
        "| Val sequences | 64 |",
        "| Seq len | 128 |",
        "| Best epoch | 30 |",
        "| Best val loss | 38.2306 |",
        "| Best val CE loss | 2.2755 |",
        "| Best val KL loss | 35.4160 |",
        "| Best val token accuracy | 48.1% |",
        "#### Acceptance",
        "| Proposed | 293 |",
        "| Accepted | 154 |",
        "| Acceptance rate | 52.6% |",
        "| Acceptance length | 2.586 |",
        "#### Benchmark",
        "| Target-only tokens/s | 32.830 |",
        "| EAGLE tokens/s | 33.230 |",
        "| EAGLE speedup | 1.01x |",
        "| 3 | 33.230 | 30.090 | 1.012 | yes | 293 | 154 | 52.6% | 99 | 2.586 | 1.556 |",
        "| 4 | 29.030 | 34.450 | 0.884 | yes | 349 | 165 | 47.3% | 90 | 2.844 | 1.833 |",
        "| 5 | 28.360 | 35.260 | 0.864 | yes | 413 | 169 | 40.9% | 80 | 2.900 | 1.900 |",
        "| Draft params | 173,824 |",
        "| Tokens/s | 25.200 |",
        "| Speedup | 0.77x |",
        "| Acceptance rate | 41.8% |",
        "| Acceptance length | 2.246 |",
        "### Disaggregated serving",
        "| Original block size | 128 |",
        "| Block size | 288 |",
        "| Params | 961,280 |",
        "| Worker startup (s) | 105.25 |",
        "| All match | yes |",
        "| Checks | 3 |",
        "| Mismatches | 0 |",
        "| Bytes by prompt len | 32=131072, 64=262144, 128=524288, 256=1048576 |",
        "#### Benchmark aggregate (median across 8 configs)",
        "| 32 | 16 | 131,072 | 12.66 | 13.50 | 14.20 | 0.000 | 206.4 | 220.0 | 190.0 |",
        "| 64 | 16 | 262,144 | 16.95 | 18.09 | 18.86 | 0.000 | 233.2 | 253.5 | 186.2 |",
        "| inprocess | 17.269 | 16.101 | 233.24 | 17.269 | 219.12 | 89.93 | 94.96 |",
        "| colocated_worker | 18.923 | 17.111 | 253.50 | 17.342 | 235.88 | 91.58 | 96.61 |",
        "| disaggregated_shm | 20.974 | 18.411 | 186.21 | 18.000 | 168.00 | 112.00 | 120.00 |",
        "#### Transport comparison",
        "| shm | 64 | — | 262,144 | 14.160 | 0.360 | 0.397 | 0.275 | 0.660 | 0.950 | 0.480 | 13.34 | 82.97 | 100.17 | — |",
        "| pipe | 64 | — | 262,144 | 15.000 | 0.400 | 0.810 | 0.673 | 0.320 | 0.390 | 0.500 | 14.00 | 90.00 | 110.00 | — |",
        "| socket | 64 | — | 262,144 | 16.000 | 0.450 | 1.100 | 0.959 | 0.240 | 0.270 | 0.550 | 15.00 | 95.00 | 120.00 | — |",
        "### TP / PP / EP",
        "| Tolerance | 0.000100 |",
        "| All within tolerance | yes |",
        "| tp | 1.53e-05 | yes |",
        "| pp | 1.05e-05 | yes |",
        "| ep | 0.00e+00 | yes |",
        "| TP | 2 | 47.230 | 1.307 | 0.654 | 21.164 | 44.8% | 27.060 | 0.391 | 0.195 | 15.925 | 58.9% | 1.50e-05 | 8.50e-06 | yes | 1000.0 | 100.0 |",
        "| TP | 4 | 143.930 | 0.599 | 0.150 | 99.312 | 69.0% | 71.940 | 0.363 | 0.091 | 51.797 | 72.0% | 1.50e-05 | 8.50e-06 | yes | 1000.0 | 100.0 |",
        "| PP | 2 | 50.740 | 1.021 | 0.510 | 12.025 | 23.7% | 20.850 | 0.539 | 0.270 | 6.255 | 30.0% | 1.50e-05 | 8.50e-06 | yes | 1000.0 | 100.0 |",
        "| PP | 4 | 111.050 | 0.833 | 0.208 | 48.307 | 43.5% | 33.320 | 0.457 | 0.114 | 16.660 | 50.0% | 1.50e-05 | 8.50e-06 | yes | 1000.0 | 100.0 |",
        "| EP | 2 | 118.170 | 0.541 | 0.271 | 39.114 | 33.1% | 49.960 | 0.504 | 0.252 | 19.984 | 40.0% | 1.50e-05 | 8.50e-06 | yes | 1000.0 | 100.0 |",
        "| EP | 4 | 292.850 | 0.576 | 0.144 | 148.475 | 50.7% | 171.060 | 0.282 | 0.070 | 107.768 | 63.0% | 1.50e-05 | 8.50e-06 | yes | 1000.0 | 100.0 |",
        "| 2 | 32.60 | 0, 0 |",
        "| 4 | 56.93 | 0, 0, 0, 0 |",
    ]
    for fragment in expected:
        assert fragment in markdown, f"missing systems fragment: {fragment}"


def test_deploy_and_computer_use_tables(built_report: dict) -> None:
    markdown = built_report["markdown"]
    expected = [
        "### Real Kubernetes deployment",
        "| Deployment ok | yes |",
        "| Cluster context | docker-desktop |",
        "| Namespace | tiny-llm |",
        "| Image | tiny-llm:1.0.0 |",
        "| Image size (MB) | 1327.94 |",
        "| Image build (s) | 136.0 |",
        "| Pods ready | 3/3 |",
        "| Health ok | yes |",
        "| Health latency (ms) | 848.7 |",
        "| Generate ok | yes |",
        "| Generate latency (ms) | 5816.9 |",
        "| Load test requests | 20 |",
        "| Load test ok | 20 |",
        "| Load test p50 (ms) | 280.5 |",
        "| Load test p95 (ms) | 357.5 |",
        "| Load test p99 (ms) | 369.6 |",
        "| Load test throughput (rps) | 11.728 |",
        "| Rollout ok | yes |",
        "| Rollout (s) | 45.4 |",
        "| Rollback ok | yes |",
        "| Rollback (s) | 40.4 |",
        "| HPA applied | yes |",
        "| Metrics server available | no |",
        "| KEDA CRD installed | no |",
        "| Cloud available | no |",
        "| Pods after rollback | 3/3 |",
        "| Rollout revision before -> after | 15 -> 16 |",
        "| Rollback revision before -> after | 16 -> 17 |",
        "#### Image",
        "| Built | yes |",
        "| Skipped | yes |",
        "| Size MB | 1327.94 |",
        "| Build seconds | 136.0 |",
        "#### Pods",
        "| tiny-llm-gateway-78654fbd99-dlq4t | Running | yes | 1/1 | 1 | desktop-control-plane | 10.244.0.20 | tiny-llm:1.0.0 | 2026-12-24T16:48:42Z |",
        "#### Pods after rollback",
        "| Count | 3 |",
        "| Ready count | 3 |",
        "| Terminating count | 1 |",
        "| Listed pods | 2 |",
        "#### Load test",
        "| Latency mean (ms) | 289.70 |",
        "| Latency p50 (ms) | 280.51 |",
        "| Latency p95 (ms) | 357.47 |",
        "| Latency p99 (ms) | 369.64 |",
        "| Throughput (rps) | 11.728 |",
        "#### Rollout",
        "| OK | yes |",
        "| Action | kubectl rollout restart |",
        "| Duration (s) | 45.43 |",
        "| Revision before | 15 |",
        "| Revision after | 16 |",
        "#### Rollback",
        "| Action | kubectl rollout undo |",
        "| Duration (s) | 40.38 |",
        "#### HPA",
        "| Applied | yes |",
        "| Metrics server available | no |",
        "#### KEDA",
        "| Manifest | deploy/k8s/keda-scaledobject.yaml |",
        "| CRD installed | no |",
        "| Applied | no |",
        "#### Cloud",
        "| Available | no |",
        "| Reason | No cloud credentials or spend budget; deployed to local Kubernetes (docker-desktop) instead. |",
        "#### Logs",
        "| Path | reports/phase11_k8s_logs.txt |",
        "| Bytes | 46,539 |",
        "| Sections | 1 |",
        "| K8s log file on disk | phase11_k8s_logs.txt |",
        "| Exists | yes |",
        "### Computer-use agent loop",
        "| Tasks | 8 |",
        "| LLM model | qwen3:1.7b |",
        "| LLM OCR successes | 6 |",
        "| LLM OCR success rate | 75.0% |",
        "| LLM OCR mean steps | 3.125 |",
        "| LLM OCR mean step latency (s) | 8.767 |",
        "| LLM OCR mean OCR latency (s) | 1.608 |",
        "| LLM OCR mean LLM latency (s) | 6.859 |",
        "| LLM OCR parse failure rate | 0.0% |",
        "| DOM oracle successes | 6 |",
        "| DOM oracle success rate | 75.0% |",
        "| DOM oracle mean steps | 3.875 |",
        "| No-op successes | 0 |",
        "| Random successes | 2 |",
        "| Random success rate | 25.0% |",
        "| OCR text exact match | 96.2% |",
        "| OCR text mean CER | 0.0385 |",
        "| OCR target detection rate | 100.0% |",
        "| OCR target detection hits / total | 11 / 11 |",
        "| Total runtime (s) | 706.23 |",
        "#### Baselines",
        "| llm_ocr | yes | 6 | 8 | 75.0% | 3.125 | 25 | 8.767 | 1.608 | 6.859 | 27.396 | 219.17 |",
        "| dom_oracle | yes | 6 | 8 | 75.0% | 3.875 | 31 | 7.588 | 0.000 | 7.314 | 29.402 | 235.22 |",
        "| noop | yes | 0 | 8 | 0.0% | 1.000 | 8 | 0.058 | 0.000 | 0.000 | 0.058 | 0.46 |",
        "| random | yes | 2 | 8 | 25.0% | 1.875 | 15 | 5.899 | 5.134 | 0.000 | 11.060 | 88.48 |",
        "#### Per-task results",
        "| click_button | click | Click the button labeled 'Export Report'. | yes | 1 | verified | yes | 1 | verified | no | yes | 2 |",
        "| fill_form | form | Enter ada@example.com in the Email address field and click… | no | 8 | max_steps | no | 8 | max_steps | no | no | 2 |",
        "#### OCR accuracy",
        "| Engine | rapidocr_onnxruntime |",
        "| Screens | 10 |",
        "| Text elements | 104 |",
        "| Exact match rate | 96.2% |",
        "| Mean CER | 0.0385 |",
        "| Target detection | 11/11 (100.0%) |",
        "| click_button | 1 | 100.0% | 0.0000 | 13 | Export Report=True |",
        "#### Failures",
        "- **fill_form:** LLM OCR failed (max_steps, 8 steps); DOM oracle also failed (max_steps, 8 steps).",
        "- **search_type:** LLM OCR failed (max_steps, 8 steps); DOM oracle also failed (max_steps, 8 steps).",
        "#### Task suite",
        "| Phase | 11 |",
        "| Suite | computer_use |",
        "| Seed | 1,337 |",
        "| Viewport | 800, 600 |",
        "| click_button | click | Click the button labeled 'Export Report'. | /buttons | 8 | Export Report | window.__state.clicked === 'Export Report' |",
    ]
    for fragment in expected:
        assert fragment in markdown, f"missing deploy/computer-use fragment: {fragment}"


def test_caveats_reproduce_what_remains(built_report: dict) -> None:
    markdown = built_report["markdown"]
    expected = [
        "## Caveats",
        "- **Judge alignment:** Judge fixture caveat.",
        "- **Human labels:** Human labels are pending.",
        "- **Golden v3:** Golden fixture caveat.",
        "- **Holdout:** Holdout fixture caveat.",
        "- **Golden baseline:** Baseline fixture caveat.",
        "- **Private holdout:** Private holdout caveat.",
        "- **Holdout history:** History caveat.",
        "- **Real-model agent evals:** Agent fixture caveat.",
        "- **Online evaluation:** Online fixture caveat.",
        "- **Safety:** Safety fixture caveat.",
        "- **Implicit signals:** Implicit fixture caveat.",
        "- **Docker sandbox v3:** Sandbox fixture caveat.",
        "- **Multimodal real evals:** Multimodal fixture caveat.",
        "- **LLM user simulator:** User simulator fixture caveat.",
        "- **Triton FlashAttention:** FlashAttention fixture caveat.",
        "- **Profiling:** Profiling fixture caveat.",
        "- **EAGLE speculative decoding:** EAGLE fixture caveat.",
        "- **Disaggregated serving:** Disaggregated fixture caveat.",
        "- **TP / PP / EP:** Parallelism fixture caveat.",
        "- **Kubernetes deployment:** K8s fixture caveat.",
        "- **Computer-use agent loop:** Computer-use fixture caveat.",
        "### Data notes",
        "- **Disaggregated verdict vs transports array:**",
        "- **Human labels naming:**",
        "- **Golden v3 split naming:**",
        "- **Kubernetes pod counts:**",
        "- **Agent guarded vs unguarded:**",
        "- **Judge degeneracies:**",
        "- **Safety guard refusal rate:**",
        "- **Safety adaptive red-team:**",
        "- **Multimodal digit MLP:**",
        "- **Profiling vs FlashAttention benchmark:**",
        "- **EAGLE loss composition:**",
        "- **Disaggregated model size:**",
        "- **Online shadow recommendation:**",
        "- **Computer-use merged passes:**",
        "- **Sandbox field naming:**",
        "## Reproduce",
        "PYTHONPATH=src python -m tiny_llm.ollama_judge",
        "PYTHONPATH=src python -m tiny_llm.human_labels",
        "PYTHONPATH=src python -m tiny_llm.golden_v3",
        "PYTHONPATH=src python -m tiny_llm.holdout",
        "PYTHONPATH=src python -m tiny_llm.agent_evals_real",
        "PYTHONPATH=src python -m tiny_llm.online_eval_real",
        "PYTHONPATH=src python -m tiny_llm.safety_real",
        "PYTHONPATH=src python -m tiny_llm.sandbox_v3",
        "PYTHONPATH=src python -m tiny_llm.multimodal_real",
        "PYTHONPATH=src python -m tiny_llm.user_simulator_llm",
        "PYTHONPATH=src python -m tiny_llm.flash_attn_triton",
        "PYTHONPATH=src python -m tiny_llm.profiling",
        "PYTHONPATH=src python -m tiny_llm.eagle",
        "PYTHONPATH=src python -m tiny_llm.disaggregated",
        "PYTHONPATH=src python -m tiny_llm.parallelism",
        "PYTHONPATH=src python -m tiny_llm.k8s_deploy",
        "PYTHONPATH=src python -m tiny_llm.computer_use",
        "PYTHONPATH=src python -m tiny_llm.phase11_report",
        "## What remains",
        "- **Human labels pending:** 0/48 labeled (48 pending)",
        "- **Cloud deployment blocked:**",
        "- **Kubernetes autoscaling incomplete:**",
        "- **qwen3-4b agent evals blocked:**",
        "- **Online qwen3:1.7b candidate/judge blocked:**",
        "- **Safety qwen3 components blocked/skipped:**",
        "- **Flash backends unavailable:**",
        "- **Nsight tools unavailable:**",
        "- **Sandbox symlink check skipped:**",
        "- **Multimodal evals are synthetic and small:**",
        "- **Systems benchmarks are CPU-only and tiny-model:**",
        "- **Golden v3 holdout privacy:**",
        "- **Judge alignment is silver-standard:**",
        "- **Computer-use scope:**",
        "- **No production traffic:**",
    ]
    for fragment in expected:
        assert fragment in markdown, f"missing caveats/reproduce fragment: {fragment}"


def test_reproduce_lists_every_phase11_module(built_report: dict) -> None:
    markdown = built_report["markdown"]
    for module in phase11_report.REPRODUCE_MODULES:
        assert f"PYTHONPATH=src python -m tiny_llm.{module}" in markdown


def test_missing_files_render_not_run_placeholders(tmp_path: Path) -> None:
    results_dir = tmp_path / "empty"
    results_dir.mkdir()
    out = tmp_path / "phase11.md"
    charts = tmp_path / "charts"
    build_report(results_dir=results_dir, out_path=out, chart_dir=charts)
    markdown = out.read_text(encoding="utf-8")
    assert "not run" in markdown
    assert "Charts skipped" in markdown
    assert not charts.exists() or not list(charts.glob("*.png"))
    for heading in REQUIRED_HEADINGS:
        assert heading in markdown


def test_empty_json_objects_do_not_crash(tmp_path: Path) -> None:
    overrides = {key: {} for key in phase11_report.RESULTS_FILES}
    results_dir = _write_results(tmp_path, overrides=overrides)
    out = tmp_path / "phase11.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    assert markdown.startswith(REQUIRED_HEADINGS[0])
    assert "## Caveats" in markdown
    assert "## Reproduce" in markdown
    assert "## What remains" in markdown


def test_malformed_json_treated_as_not_run(tmp_path: Path) -> None:
    overrides = {key: "{not valid json" for key in phase11_report.RESULTS_FILES}
    results_dir = _write_results(tmp_path, overrides=overrides)
    out = tmp_path / "phase11.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    assert "not run" in markdown
    assert "Charts skipped" in markdown


def test_partial_results_render_missing_sections_as_not_run(tmp_path: Path) -> None:
    overrides = {
        key: None for key in phase11_report.RESULTS_FILES if key != "judge"
    }
    results_dir = _write_results(tmp_path, overrides=overrides)
    for key, value in overrides.items():
        if value is None:
            (results_dir / phase11_report.RESULTS_FILES[key]).unlink()
    out = tmp_path / "phase11.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    assert "### Judge alignment across 0.5B, 1.7B, and 4B" in markdown
    assert "### Golden v3 composition and flywheel wiring" in markdown
    assert "not run" in markdown
    assert "phase11_golden_results.json" in markdown


def test_chart_links_relative_when_chart_dir_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for renderer in (
        "_render_judge_chart",
        "_render_golden_chart",
        "_render_agent_chart",
        "_render_online_safety_chart",
        "_render_multimodal_chart",
        "_render_systems_chart",
        "_render_deploy_chart",
    ):
        monkeypatch.setattr(phase11_report, renderer, lambda *args: True)
    results_dir = _write_results(tmp_path)
    out = tmp_path / "out" / "nested" / "phase11.md"
    charts = tmp_path / "charts"
    build_report(results_dir=results_dir, out_path=out, chart_dir=charts)
    markdown = out.read_text(encoding="utf-8")
    for name in CHART_NAMES:
        assert f"](../../charts/{name})" in markdown


def test_charts_skipped_when_matplotlib_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase11.md"
    charts = tmp_path / "charts"
    monkeypatch.setattr(phase11_report, "_pyplot", lambda: None)
    build_report(results_dir=results_dir, out_path=out, chart_dir=charts)
    markdown = out.read_text(encoding="utf-8")
    assert "Charts skipped" in markdown
    assert not charts.exists() or not list(charts.glob("*.png"))
    for name in CHART_NAMES:
        assert f"](charts/{name})" not in markdown


def test_build_parser_defaults_and_custom_args() -> None:
    parser = build_parser()
    defaults = parser.parse_args([])
    assert defaults.results_dir == "reports"
    assert defaults.out == "reports/phase11.md"
    assert defaults.chart_dir == "reports"
    custom = parser.parse_args(
        ["--results-dir", "r", "--out", "o.md", "--chart-dir", "c"]
    )
    assert custom.results_dir == "r"
    assert custom.out == "o.md"
    assert custom.chart_dir == "c"


def test_cli_main_writes_report_and_prints_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase11.md"
    charts = tmp_path / "charts"
    code = main(
        [
            "--results-dir",
            str(results_dir),
            "--out",
            str(out),
            "--chart-dir",
            str(charts),
        ]
    )
    assert code == 0
    captured = capsys.readouterr()
    assert f"Wrote report: {out}" in captured.out
    for name in CHART_NAMES:
        assert str(charts / name) in captured.out
    assert out.exists()


def test_cli_main_with_missing_results_succeeds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results_dir = tmp_path / "missing"
    results_dir.mkdir()
    out = tmp_path / "phase11.md"
    code = main(
        [
            "--results-dir",
            str(results_dir),
            "--out",
            str(out),
            "--chart-dir",
            str(tmp_path / "charts"),
        ]
    )
    assert code == 0
    captured = capsys.readouterr()
    assert "Skipped chart" in captured.out
    assert out.exists()


def test_real_report_contains_key_numbers() -> None:
    report_path = REPORTS_DIR / "phase11.md"
    if not report_path.exists():
        pytest.skip("reports/phase11.md has not been generated")
    markdown = report_path.read_text(encoding="utf-8")
    for heading in REQUIRED_HEADINGS:
        assert heading in markdown
    for fragment in (
        "0.429",
        "62.5%",
        "160",
        "153/160",
        "3/3",
        "16/16",
        "6/8",
        "9.77e-04",
        "52.6%",
    ):
        assert fragment in markdown, f"missing real-report fragment: {fragment}"
    for name in CHART_NAMES:
        assert f"]({name})" in markdown
        _assert_png(REPORTS_DIR / name)


def test_real_report_numbers_match_real_json() -> None:
    report_path = REPORTS_DIR / "phase11.md"
    if not report_path.exists():
        pytest.skip("reports/phase11.md has not been generated")
    markdown = report_path.read_text(encoding="utf-8")

    def load(name: str) -> dict:
        return json.loads((REPORTS_DIR / name).read_text(encoding="utf-8"))

    judge = load("phase11_judge_results.json")
    kappa = judge["summary"]["judges"]["qwen3:4b"]["binary_kappa_vs_binary_rubric"]
    assert f"{kappa:.3f}" in markdown
    swap = judge["pairwise"]["position_swap"]["consistency_rate"]
    assert f"{swap * 100:.1f}%" in markdown

    golden = load("phase11_golden_results.json")
    combined = golden["combined"]
    assert f"{combined['raw_passed']}/{combined['total']}" in markdown
    assert str(combined["total"]) in markdown

    k8s = load("phase11_k8s_results.json")
    summary = k8s["summary"]
    assert f"{summary['pods_ready']}/{summary['pods_total']}" in markdown

    sandbox = load("phase11_sandbox_results.json")
    sandbox_summary = sandbox["summary"]
    assert (
        f"{sandbox_summary['isolation_checks_passed']}/{sandbox_summary['isolation_checks_total']}"
        in markdown
    )

    computer = load("phase11_computer_use_results.json")
    computer_summary = computer["summary"]
    assert (
        f"{computer_summary['llm_ocr_successes']}/{computer_summary['num_tasks']}"
        in markdown
    )

    flash = load("phase11_flash_attn_results.json")
    max_diff = flash["summary"]["correctness"]["max_abs_diff_overall"]
    assert f"{max_diff:.2e}" in markdown

    eagle = load("phase11_eagle_results.json")
    acceptance = eagle["summary"]["acceptance_rate"]
    assert f"{acceptance * 100:.1f}%" in markdown
