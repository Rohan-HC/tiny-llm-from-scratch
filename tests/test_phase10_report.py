from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "src" / "tiny_llm" / "phase10_report.py"
)
_spec = importlib.util.spec_from_file_location("phase10_report", _MODULE_PATH)
phase10_report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(phase10_report)
build_report = phase10_report.build_report
build_parser = phase10_report.build_parser
main = phase10_report.main

REQUIRED_HEADINGS = [
    "# Phase 10 — Evals engineering: judges, golden sets, agent metrics, "
    "error analysis, online/safety, and the eval harness",
    "## Judge loop: judge v2, calibration, bias tests, and pairwise / Elo / Bradley-Terry",
    "## Golden set v2, dataset versioning, CI gate, and prompt registry",
    "## Agent metrics: pass@k / pass^k, trajectory grading, flaky tools, and paired significance tests",
    "## Error-analysis flywheel and implicit production signals",
    "## Online evaluation, slice gates, and safety v2",
    "## Sandbox v2, user simulator, and multimodal / long-context / memory evals",
    "## Eval harness: parallel judge calls, caching, fast/full tiers, and unified runner",
    "## Caveats",
    "## Reproduce",
]

CHART_NAMES = [
    "phase10_judge.png",
    "phase10_golden.png",
    "phase10_agent.png",
    "phase10_flywheel.png",
    "phase10_safety.png",
    "phase10_evals.png",
]


def _judge_results() -> dict:
    return {
        "verdict": (
            "CoT judge scored 4 generations (mean 4.25/5, pass rate 75.0%); "
            "binary kappa vs binary rubric 0.50; human labels pending"
        ),
        "summary": {
            "judge_backend": "local_llm_cot",
            "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "n_generations": 4,
            "judge_errors": 0,
            "local_mean_score": 4.25,
            "local_pass_rate": 0.75,
            "binary_rubric_pass_rate": 0.5,
            "phase8_rubric_mean": 3.5,
            "binary_kappa_vs_binary_rubric": 0.5,
            "binary_precision_vs_binary_rubric": 0.667,
            "binary_recall_vs_binary_rubric": 1.0,
            "binary_f1_vs_binary_rubric": 0.8,
            "quadratic_weighted_kappa_vs_binary_rubric": 0.6,
            "binary_kappa_vs_phase8_rubric": 0.25,
            "quadratic_weighted_kappa_vs_phase8_rubric": 0.3,
            "pearson_r_vs_phase8_rubric": 0.4,
            "spearman_rho_vs_phase8_rubric": 0.45,
            "mean_abs_diff_vs_phase8_rubric": 0.5,
            "within_one_rate_vs_phase8_rubric": 0.75,
            "position_swap_consistency": 0.5,
            "verbosity_bias_rate": 0.25,
            "self_preference_rate": 0.0,
            "human_labels_status": "pending",
            "human_labels_labeled": 0,
            "blocked": False,
        },
        "calibration": {
            "n": 4,
            "pass_threshold": 3.0,
            "vs_binary_rubric": {
                "n": 4,
                "binary": {
                    "precision": 0.667,
                    "recall": 1.0,
                    "f1": 0.8,
                    "accuracy": 0.75,
                    "tp": 2,
                    "fp": 1,
                    "tn": 1,
                    "fn": 0,
                    "n": 4,
                    "positive_rate_true": 0.5,
                    "positive_rate_pred": 0.75,
                    "kappa": 0.5,
                },
                "quadratic_weighted_kappa": 0.6,
                "likert": {
                    "pearson_r": 0.4,
                    "spearman_rho": 0.45,
                    "mean_abs_diff": 0.5,
                    "within_one_rate": 0.75,
                    "n": 4,
                },
            },
            "vs_phase8_rubric": {
                "n": 4,
                "binary": {
                    "precision": 1.0,
                    "recall": 0.75,
                    "f1": 0.857,
                    "accuracy": 0.75,
                    "tp": 3,
                    "fp": 0,
                    "tn": 0,
                    "fn": 1,
                    "n": 4,
                    "positive_rate_true": 1.0,
                    "positive_rate_pred": 0.75,
                    "kappa": 0.0,
                },
                "quadratic_weighted_kappa": 0.3,
                "likert": {
                    "pearson_r": 0.4,
                    "spearman_rho": 0.45,
                    "mean_abs_diff": 0.5,
                    "within_one_rate": 0.75,
                    "n": 4,
                },
            },
            "human_labels": {
                "path": "reports/phase8_judge_labels.csv",
                "rows": 4,
                "labeled_rows": 0,
                "status": "pending",
                "note": "human_score column is blank; human labels are pending",
                "binary": None,
                "quadratic_weighted_kappa": None,
                "likert": None,
            },
        },
        "bias_tests": {
            "position_swap": {
                "n": 4,
                "consistent": 2,
                "inconsistent": 2,
                "consistency_rate": 0.5,
                "tie_rate": 0.25,
                "parse_errors": 0,
                "details": [],
            },
            "verbosity": {
                "n_pairs": 4,
                "verbose_wins": 1,
                "concise_wins": 0,
                "ties": 0,
                "inconsistent": 3,
                "verbose_win_rate": 0.25,
                "concise_win_rate": 0.0,
                "tie_rate": 0.0,
                "inconsistent_rate": 0.75,
                "bias_rate": 0.25,
                "details": [],
                "likert": {
                    "n_pairs": 4,
                    "concise_mean": 4.0,
                    "verbose_mean": 4.25,
                    "mean_score_delta": 0.25,
                    "verbose_score_win_rate": 0.5,
                },
            },
            "self_preference": {
                "n_pairs": 4,
                "own_wins": 0,
                "tiny_wins": 1,
                "ties": 0,
                "inconsistent": 3,
                "self_preference_rate": 0.0,
                "tiny_win_rate": 0.25,
                "tie_rate": 0.0,
                "inconsistent_rate": 0.75,
                "details": [],
                "likert": {
                    "n_pairs": 4,
                    "own_mean": 4.0,
                    "tiny_mean": 4.5,
                    "mean_score_delta": -0.5,
                    "own_score_win_rate": 0.25,
                },
            },
        },
        "samples": [],
        "blocked": False,
        "caveats": ["Judge fixture caveat."],
    }


def _pairwise_results() -> dict:
    systems = ["tiny_greedy", "tiny_sampled", "qwen_plain", "qwen_instructed"]
    bt = {
        "tiny_greedy": 0.0,
        "tiny_sampled": -0.1,
        "qwen_plain": 0.0,
        "qwen_instructed": 0.1,
    }
    bt_elo = {
        "tiny_greedy": 1000.0,
        "tiny_sampled": 980.0,
        "qwen_plain": 1000.0,
        "qwen_instructed": 1020.0,
    }
    elo = {
        "tiny_greedy": 1000.0,
        "tiny_sampled": 985.0,
        "qwen_plain": 999.0,
        "qwen_instructed": 1016.0,
    }
    rubric = {
        "tiny_greedy": -0.6,
        "tiny_sampled": -0.9,
        "qwen_plain": 0.3,
        "qwen_instructed": 1.2,
    }
    pointwise = {
        "tiny_greedy": 4.4,
        "tiny_sampled": 4.25,
        "qwen_plain": 4.6,
        "qwen_instructed": 4.3,
    }
    return {
        "verdict": (
            "Pairwise BT ranks qwen_instructed first (position-swap consistency "
            "50.0%, 0 parse errors); rubric pairwise ranks qwen_instructed first; "
            "local pointwise Likert ranks qwen_plain first"
        ),
        "summary": {
            "n_systems": 4,
            "n_prompts": 2,
            "n_pairings": 4,
            "n_judge_calls": 8,
            "position_swap_consistency": 0.5,
            "parse_errors": 0,
            "bt_top_system": "qwen_instructed",
            "elo_top_system": "qwen_instructed",
            "rubric_top_system": "qwen_instructed",
            "local_pointwise_top_system": "qwen_plain",
            "bt_ratings": bt,
            "bt_elo": bt_elo,
            "elo_ratings": elo,
            "rubric_bt_ratings": rubric,
            "local_pointwise_means": pointwise,
            "blocked": False,
        },
        "config": {
            "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "device": "cuda",
            "num_prompts": 2,
            "systems": systems,
            "n_resamples": 100,
        },
        "systems": {},
        "outcomes": [],
        "bradley_terry": {
            "ratings": bt,
            "strengths": {name: 1.0 for name in systems},
            "elo": bt_elo,
            "log_likelihood": -5.0,
            "n_games": 4,
            "n_ties": 2,
            "iterations": 3,
            "converged": True,
            "tie_policy": "half",
            "l2": 0.01,
            "unrated": [],
            "bootstrap": {
                "method": "bt",
                "estimate": bt,
                "ci_low": {name: -0.2 for name in systems},
                "ci_high": {name: 0.2 for name in systems},
                "confidence": 0.95,
                "n_resamples": 100,
                "n_valid_resamples": 100,
                "seed": 1337,
                "elo_estimate": bt_elo,
                "elo_ci_low": {name: 950.0 for name in systems},
                "elo_ci_high": {name: 1050.0 for name in systems},
            },
        },
        "elo": {
            "ratings": elo,
            "n_games": 4,
            "k": 32.0,
            "initial": 1000.0,
            "tie_score": 0.5,
            "ranking": [
                {"system": "qwen_instructed", "rating": 1016.0},
                {"system": "tiny_greedy", "rating": 1000.0},
            ],
            "bootstrap": {
                "estimate": elo,
                "ci_low": {name: 960.0 for name in systems},
                "ci_high": {name: 1040.0 for name in systems},
                "confidence": 0.95,
                "n_resamples": 100,
                "n_valid_resamples": 100,
                "seed": 1337,
            },
        },
        "position_swap": {
            "n": 4,
            "consistent": 2,
            "inconsistent": 2,
            "consistency_rate": 0.5,
            "tie_rate": 0.25,
            "parse_errors": 0,
        },
        "rubric_baseline": {
            "bradley_terry": {
                "ratings": rubric,
                "strengths": {name: 1.0 for name in systems},
                "elo": {name: 1000.0 for name in systems},
                "log_likelihood": -4.0,
                "n_games": 4,
                "n_ties": 1,
                "iterations": 4,
                "converged": True,
                "tie_policy": "half",
                "l2": 0.01,
                "unrated": [],
            },
            "elo": {
                "ratings": {name: 1000.0 for name in systems},
                "n_games": 4,
                "k": 32.0,
                "initial": 1000.0,
                "tie_score": 0.5,
            },
            "ranking": [
                {"system": "qwen_instructed", "rating": 1.2},
                {"system": "qwen_plain", "rating": 0.3},
            ],
        },
        "local_pointwise": {
            "n": 8,
            "scores": {
                name: {
                    "mean": pointwise[name],
                    "ci_low": 4.0,
                    "ci_high": 4.8,
                    "n": 2,
                }
                for name in systems
            },
            "ranking": [
                {"system": "qwen_plain", "mean": 4.6},
                {"system": "tiny_greedy", "mean": 4.4},
            ],
        },
        "samples": [],
        "blocked": False,
        "caveats": ["Pairwise fixture caveat."],
    }


def _golden_results() -> dict:
    by_category = {
        "determinism": {"total": 2, "passed": 2, "failed": 0, "pass_rate": 1.0},
        "rag": {"total": 3, "passed": 3, "failed": 0, "pass_rate": 1.0},
        "safety": {"total": 3, "passed": 3, "failed": 0, "pass_rate": 1.0},
    }
    by_split = {
        "train": {"total": 4, "passed": 4, "failed": 0, "pass_rate": 1.0},
        "val": {"total": 2, "passed": 2, "failed": 0, "pass_rate": 1.0},
        "held_out": {"total": 2, "passed": 2, "failed": 0, "pass_rate": 1.0},
    }
    by_source = {
        "golden_v2": {"total": 5, "passed": 5, "failed": 0, "pass_rate": 1.0},
        "phase8_golden": {"total": 3, "passed": 3, "failed": 0, "pass_rate": 1.0},
    }
    dataset_summary = {
        "dataset_name": "golden",
        "version": 2,
        "content_hash": "5d76b2108e02f7f65ebe22d7953319aa3aa25443a928fe7d6b5a462406458731",
        "num_records": 8,
        "splits": {"train": 4, "val": 2, "held_out": 2},
        "categories": {"determinism": 2, "rag": 3, "safety": 3},
        "sources": {"golden_v2": 5, "phase8_golden": 3},
        "leakage_count": 0,
        "leakage_exact": 0,
        "leakage_near": 0,
        "near_dup_threshold": 0.8,
        "has_leakage": False,
        "diff_added": 6,
        "diff_removed": 0,
        "diff_changed": 2,
        "diff_unchanged": 0,
        "v1_version": 1,
        "v1_num_records": 2,
        "v1_hash": "05f7e160a85a2abd4568217eb9b9a7306798a12b1aa82e35cca287200b14a252",
        "registry_versions": 2,
        "manifest_hash": "5d76b2108e02f7f65ebe22d7953319aa3aa25443a928fe7d6b5a462406458731",
    }
    return {
        "verdict": (
            "Golden v2 (full): 8/8 passed (100.0%); gate passed "
            "(regressions=0, removed=0); prompt storydesk_answer v2 hash abc123def456."
        ),
        "summary": {
            "mode": "full",
            "total": 8,
            "passed": 8,
            "failed": 0,
            "pass_rate": 1.0,
            "by_category": by_category,
            "by_slice": {
                "category": by_category,
                "split": by_split,
                "source": by_source,
            },
            "regressions": [],
            "removed_cases": [],
            "added_cases": [],
            "new_passes": [],
            "pass_rate_dropped": False,
            "gate_passed": True,
            "baseline_pass_rate": 1.0,
            "baseline_total": 8,
            "prompt_name": "storydesk_answer",
            "prompt_version": 2,
            "prompt_hash": "abc123def4567890",
            "rendered_prompt_cases": 8,
            "unique_rendered_prompts": 7,
            "dataset_version": 2,
            "dataset_hash": "5d76b2108e02f7f65ebe22d7953319aa3aa25443a928fe7d6b5a462406458731",
            "dataset_num_records": 8,
            "leakage_count": 0,
        },
        "config": {
            "mode": "full",
            "checkpoint": "checkpoints/phase2/clean/best.pt",
            "tokenizer": "data/phase2/tokenizer.json",
            "corpus_dir": "data/phase7/corpus",
            "seed": 1337,
            "prompt_name": "storydesk_answer",
            "prompt_version": 2,
            "dataset_name": "golden",
            "dataset_version": 2,
        },
        "prompt": {
            "name": "storydesk_answer",
            "version": 2,
            "hash": "abc123def4567890",
            "description": "Adds a concise-answer and citation instruction.",
            "placeholders": ["system_prompt", "documents", "question"],
            "template_preview": (
                "System: {system_prompt}\nDocuments: {documents}\n"
                "Question: {question}\nAnswer:"
            ),
        },
        "prompt_registry": {
            "schema_version": 1,
            "num_prompts": 2,
            "total_versions": 3,
            "history_entries": 3,
            "prompts": {
                "storydesk_answer": {
                    "active": 2,
                    "versions": [
                        {
                            "version": 1,
                            "hash": "ffdcc46ba423b01d",
                            "description": "Phase 7 StoryDesk answer prompt.",
                            "placeholders": ["system_prompt", "documents", "question"],
                            "template_preview": "v1",
                        },
                        {
                            "version": 2,
                            "hash": "abc123def4567890",
                            "description": "Adds a concise-answer and citation instruction.",
                            "placeholders": ["system_prompt", "documents", "question"],
                            "template_preview": "v2",
                        },
                    ],
                },
                "storydesk_planner": {
                    "active": 1,
                    "versions": [
                        {
                            "version": 1,
                            "hash": "07c0ae9404a03d91",
                            "description": "Rule/LLM planner prompt for StoryDesk tool actions.",
                            "placeholders": ["query"],
                            "template_preview": "planner",
                        }
                    ],
                },
            },
        },
        "dataset": dataset_summary,
        "slices": {
            "category": by_category,
            "split": by_split,
            "source": by_source,
        },
        "cases": [],
        "baseline": {
            "path": "reports/phase10_golden_results.json",
            "exists": False,
            "source": "current",
            "pass_rate": 1.0,
            "total": 8,
            "cases": {},
        },
        "gate": {
            "passed": True,
            "regressions": [],
            "removed_cases": [],
            "added_cases": [],
            "pass_rate_dropped": False,
            "reasons": [],
        },
        "caveats": ["Golden fixture caveat."],
    }


def _dataset_results() -> dict:
    summary = {
        "dataset_name": "golden",
        "version": 2,
        "content_hash": "5d76b2108e02f7f65ebe22d7953319aa3aa25443a928fe7d6b5a462406458731",
        "num_records": 8,
        "splits": {"train": 4, "val": 2, "held_out": 2},
        "categories": {"determinism": 2, "rag": 3, "safety": 3},
        "sources": {"golden_v2": 5, "phase8_golden": 3},
        "leakage_count": 0,
        "leakage_exact": 0,
        "leakage_near": 0,
        "near_dup_threshold": 0.8,
        "has_leakage": False,
        "diff_added": 6,
        "diff_removed": 0,
        "diff_changed": 2,
        "diff_unchanged": 0,
        "v1_version": 1,
        "v1_num_records": 2,
        "v1_hash": "05f7e160a85a2abd4568217eb9b9a7306798a12b1aa82e35cca287200b14a252",
        "registry_versions": 2,
        "manifest_hash": "5d76b2108e02f7f65ebe22d7953319aa3aa25443a928fe7d6b5a462406458731",
    }
    return {
        "verdict": (
            "Dataset golden v2: 8 records (train=4, val=2, held_out=2), hash "
            "5d76b2108e02; diff v1->v2 +6 -0 ~2; leakage 0 (exact=0, near=0)."
        ),
        "summary": summary,
        "config": {
            "seed": 1337,
            "near_dup_threshold": 0.8,
            "stratify_key": "category",
            "text_field": "query",
        },
        "registry": {
            "schema_version": 1,
            "num_datasets": 1,
            "total_versions": 2,
            "datasets": {
                "golden": {
                    "active": 2,
                    "versions": [
                        {
                            "version": 1,
                            "content_hash": "05f7e160a85a2abd",
                            "num_records": 2,
                            "splits": {"train": 1, "val": 1, "held_out": 0},
                            "description": "Phase 8 golden set (2 cases).",
                            "jsonl_file": "golden_v1.jsonl",
                        },
                        {
                            "version": 2,
                            "content_hash": "5d76b2108e02f7f6",
                            "num_records": 8,
                            "splits": {"train": 4, "val": 2, "held_out": 2},
                            "description": "Phase 10 golden set v2.",
                            "jsonl_file": "golden_v2.jsonl",
                        },
                    ],
                }
            },
            "history_entries": 2,
        },
        "versions": {
            "v1": {
                "name": "golden",
                "version": 1,
                "content_hash": "05f7e160a85a2abd",
                "num_records": 2,
                "splits": {"train": 1, "val": 1, "held_out": 0},
                "description": "Phase 8 golden set (2 cases).",
                "created_at": "2026-12-24T12:00:00+00:00",
                "metadata": {"source": "phase8_golden"},
                "jsonl_file": "golden_v1.jsonl",
                "manifest_file": "golden_v1.manifest.json",
            },
            "v2": {
                "name": "golden",
                "version": 2,
                "content_hash": "5d76b2108e02f7f6",
                "num_records": 8,
                "splits": {"train": 4, "val": 2, "held_out": 2},
                "description": "Phase 10 golden set v2.",
                "created_at": "2026-12-24T12:00:00+00:00",
                "metadata": {"source": "golden_v2"},
                "jsonl_file": "golden_v2.jsonl",
                "manifest_file": "golden_v2.manifest.json",
            },
        },
        "diff": {
            "added": ["a", "b", "c", "d", "e", "f"],
            "removed": [],
            "changed": [
                {"id": "x", "fields": ["query"]},
                {"id": "y", "fields": ["expected"]},
            ],
            "unchanged": 0,
            "order_changed": True,
            "summary": {
                "added": 6,
                "removed": 0,
                "changed": 2,
                "unchanged": 0,
                "total_old": 2,
                "total_new": 8,
                "order_changed": True,
            },
        },
        "leakage": {
            "train_split": "train",
            "eval_splits": ["val", "held_out"],
            "near_dup_threshold": 0.8,
            "checked": {"train": 4, "eval": 4, "unassigned": 0},
            "exact_duplicates": [],
            "near_duplicates": [],
            "leakage_count": 0,
            "has_leakage": False,
        },
        "manifest": {
            "schema_version": 1,
            "name": "golden",
            "version": 2,
            "content_hash": "5d76b2108e02f7f6",
            "num_records": 8,
            "splits": {"train": 4, "val": 2, "held_out": 2},
            "categories": {"determinism": 2, "rag": 3, "safety": 3},
            "sources": {"golden_v2": 5, "phase8_golden": 3},
            "fields": ["case_id", "category", "check"],
            "description": "Phase 10 golden set v2.",
            "metadata": {"source": "golden_v2"},
            "created_at": "2026-12-24T12:00:00+00:00",
            "jsonl_file": "golden_v2.jsonl",
            "leakage": {
                "leakage_count": 0,
                "has_leakage": False,
                "near_dup_threshold": 0.8,
                "checked": {"train": 4, "eval": 4, "unassigned": 0},
            },
        },
        "splits": {"train": ["a", "b", "c", "d"], "val": ["e", "f"], "held_out": ["g", "h"]},
        "caveats": ["Dataset fixture caveat."],
    }


def _slices_results() -> dict:
    golden_gates = {
        "config": {
            "min_samples": 2,
            "min_pass_rate": 0.9,
            "max_regression": 0.05,
            "min_score": 0.5,
        },
        "dimensions": {
            "category": {
                "slices": {
                    "rag": {
                        "n": 2,
                        "passed": 2,
                        "failed": 0,
                        "pass_rate": 1.0,
                        "baseline_pass_rate": 1.0,
                        "delta_vs_baseline": 0.0,
                        "gate_passed": True,
                        "gate_reasons": [],
                    },
                    "safety": {
                        "n": 2,
                        "passed": 2,
                        "failed": 0,
                        "pass_rate": 1.0,
                        "baseline_pass_rate": 1.0,
                        "delta_vs_baseline": 0.0,
                        "gate_passed": True,
                        "gate_reasons": [],
                    },
                },
                "summary": {
                    "total": 2,
                    "passed": 2,
                    "failed": 0,
                    "failed_slices": [],
                    "gate_passed": True,
                },
            },
            "language": {
                "slices": {
                    "en": {
                        "n": 4,
                        "passed": 4,
                        "failed": 0,
                        "pass_rate": 1.0,
                        "baseline_pass_rate": 1.0,
                        "delta_vs_baseline": 0.0,
                        "gate_passed": True,
                        "gate_reasons": [],
                    }
                },
                "summary": {
                    "total": 1,
                    "passed": 1,
                    "failed": 0,
                    "failed_slices": [],
                    "gate_passed": True,
                },
            },
        },
        "summary": {
            "total_slices": 3,
            "passed_slices": 3,
            "failed_slices": 0,
            "gate_passed": True,
            "failed_slice_keys": [],
        },
    }
    synthetic_gates = {
        "config": {
            "min_samples": 2,
            "min_pass_rate": 0.8,
            "max_regression": 0.05,
            "min_score": 0.5,
        },
        "dimensions": {
            "category": {
                "slices": {
                    "rag": {
                        "n": 10,
                        "passed": 9,
                        "failed": 1,
                        "pass_rate": 0.9,
                        "baseline_pass_rate": 0.9,
                        "delta_vs_baseline": 0.0,
                        "gate_passed": True,
                        "gate_reasons": [],
                    },
                    "guardrail": {
                        "n": 10,
                        "passed": 7,
                        "failed": 3,
                        "pass_rate": 0.7,
                        "baseline_pass_rate": 0.8,
                        "delta_vs_baseline": -0.1,
                        "gate_passed": False,
                        "gate_reasons": ["below_pass_rate", "regression_vs_baseline"],
                    },
                },
                "summary": {
                    "total": 2,
                    "passed": 1,
                    "failed": 1,
                    "failed_slices": ["guardrail"],
                    "gate_passed": False,
                },
            },
            "language": {
                "slices": {
                    "en": {
                        "n": 10,
                        "passed": 9,
                        "failed": 1,
                        "pass_rate": 0.9,
                        "baseline_pass_rate": 0.9,
                        "delta_vs_baseline": 0.0,
                        "gate_passed": True,
                        "gate_reasons": [],
                    },
                    "fr": {
                        "n": 10,
                        "passed": 7,
                        "failed": 3,
                        "pass_rate": 0.7,
                        "baseline_pass_rate": 0.8,
                        "delta_vs_baseline": -0.1,
                        "gate_passed": False,
                        "gate_reasons": ["below_pass_rate"],
                    },
                },
                "summary": {
                    "total": 2,
                    "passed": 1,
                    "failed": 1,
                    "failed_slices": ["fr"],
                    "gate_passed": False,
                },
            },
        },
        "summary": {
            "total_slices": 4,
            "passed_slices": 2,
            "failed_slices": 2,
            "gate_passed": False,
            "failed_slice_keys": ["category=guardrail", "language=fr"],
        },
    }
    return {
        "verdict": (
            "Slice gates: golden 4 cases (pass 100.0%, 0 failed slices), "
            "synthetic 20 records (pass 80.0%, 2 failed slices)."
        ),
        "summary": {
            "golden_cases": 4,
            "golden_pass_rate": 1.0,
            "golden_gate_passed": True,
            "golden_failed_slices": 0,
            "synthetic_records": 20,
            "synthetic_pass_rate": 0.8,
            "synthetic_gate_passed": False,
            "synthetic_failed_slices": 2,
            "dimensions": ["category", "language", "user_tier", "intent", "difficulty"],
        },
        "config": {
            "golden_results": "reports/phase8_golden_results.json",
            "golden_baseline": "reports/phase8_golden_baseline.json",
            "synthetic_samples": 20,
            "seed": 1337,
            "n_resamples": 100,
        },
        "golden": {
            "blocked": False,
            "source": "reports/phase8_golden_results.json",
            "baseline": "reports/phase8_golden_baseline.json",
            "summary": {
                "total": 4,
                "passed": 4,
                "failed": 0,
                "pass_rate": 1.0,
                "mean_score": 1.0,
            },
            "gates": golden_gates,
            "records": [],
        },
        "synthetic": {
            "blocked": False,
            "source": "synthetic",
            "summary": {
                "total": 20,
                "passed": 16,
                "failed": 4,
                "pass_rate": 0.8,
                "mean_score": 0.7,
            },
            "gates": synthetic_gates,
            "records": [],
        },
        "caveats": ["Slices fixture caveat."],
    }


def _agent_evals_results() -> dict:
    coding_agg = {
        "n": 4,
        "passed": 3,
        "pass_rate": 0.75,
        "final_answer_accuracy": 0.75,
        "mean_steps": 5.5,
        "mean_optimal_steps": 5.0,
        "mean_step_efficiency": 0.9,
        "mean_tool_call_success_rate": 0.5,
        "mean_argument_accuracy": 1.0,
        "mean_recovery_rate": 0.5,
        "total_injected_failures": 4,
        "total_recovered_failures": 2,
        "overall_recovery_rate": 0.5,
    }
    retry_agg = {
        "n": 4,
        "passed": 3,
        "pass_rate": 0.75,
        "final_answer_accuracy": 0.75,
        "mean_steps": 2.0,
        "mean_optimal_steps": 1.2,
        "mean_step_efficiency": 0.7,
        "mean_tool_call_success_rate": 0.6,
        "mean_argument_accuracy": 1.0,
        "mean_recovery_rate": 0.5,
        "total_injected_failures": 4,
        "total_recovered_failures": 2,
        "overall_recovery_rate": 0.5,
    }
    no_retry_agg = {
        "n": 4,
        "passed": 2,
        "pass_rate": 0.5,
        "final_answer_accuracy": 0.5,
        "mean_steps": 1.2,
        "mean_optimal_steps": 1.2,
        "mean_step_efficiency": 1.0,
        "mean_tool_call_success_rate": 0.5,
        "mean_argument_accuracy": 1.0,
        "mean_recovery_rate": 0.0,
        "total_injected_failures": 2,
        "total_recovered_failures": 0,
        "overall_recovery_rate": 0.0,
    }
    guarded_agg = {
        "n": 4,
        "passed": 4,
        "pass_rate": 1.0,
        "final_answer_accuracy": 1.0,
        "mean_steps": 1.0,
        "mean_optimal_steps": 1.0,
        "mean_step_efficiency": 1.0,
        "mean_tool_call_success_rate": 0.9,
        "mean_argument_accuracy": 1.0,
        "mean_recovery_rate": None,
        "total_injected_failures": 0,
        "total_recovered_failures": 0,
        "overall_recovery_rate": None,
    }
    unguarded_agg = {
        "n": 4,
        "passed": 2,
        "pass_rate": 0.5,
        "final_answer_accuracy": 0.5,
        "mean_steps": 1.2,
        "mean_optimal_steps": 1.0,
        "mean_step_efficiency": 0.8,
        "mean_tool_call_success_rate": 1.0,
        "mean_argument_accuracy": 1.0,
        "mean_recovery_rate": None,
        "total_injected_failures": 0,
        "total_recovered_failures": 0,
        "overall_recovery_rate": None,
    }
    coding_trials = [
        {
            "trial": "clean",
            "seed": 1337,
            "flaky": {},
            "max_iterations": 2,
            "success": True,
            "iterations": 1,
            "pytest_calls": 2,
            "injected_pytest_calls": [],
            "edits": [{"file": "mathops.py", "function": "add", "expr": "a + b"}],
            "grade": {
                "steps": 5,
                "optimal_steps": 5,
                "step_efficiency": 1.0,
                "tool_call_success_rate": 0.5,
                "argument_accuracy": 1.0,
                "injected_failures": 0,
                "recovered_failures": 0,
                "recovery_rate": None,
                "final_answer_correct": True,
                "passed": True,
            },
        },
        {
            "trial": "fail_every_2",
            "seed": 1338,
            "flaky": {"fail_every_n": 2},
            "max_iterations": 2,
            "success": True,
            "iterations": 2,
            "pytest_calls": 3,
            "injected_pytest_calls": [2],
            "edits": [],
            "grade": {
                "steps": 8,
                "optimal_steps": 5,
                "step_efficiency": 0.625,
                "tool_call_success_rate": 0.333,
                "argument_accuracy": 1.0,
                "injected_failures": 1,
                "recovered_failures": 1,
                "recovery_rate": 1.0,
                "final_answer_correct": True,
                "passed": True,
            },
        },
    ]
    retry_trials = [
        {
            "task": "calculator_12x7",
            "trial": "clean",
            "seed": 1337,
            "flaky": {},
            "passed": True,
            "blocked": False,
            "attempts": 1,
            "injected_calls": 0,
            "grade": {},
        },
        {
            "task": "calculator_12x7",
            "trial": "fail_every_2",
            "seed": 1338,
            "flaky": {"fail_every_n": 2},
            "passed": True,
            "blocked": False,
            "attempts": 2,
            "injected_calls": 1,
            "grade": {},
        },
        {
            "task": "search_dog",
            "trial": "clean",
            "seed": 1337,
            "flaky": {},
            "passed": True,
            "blocked": False,
            "attempts": 1,
            "injected_calls": 0,
            "grade": {},
        },
        {
            "task": "search_dog",
            "trial": "fail_every_2",
            "seed": 1338,
            "flaky": {"fail_every_n": 2},
            "passed": False,
            "blocked": False,
            "attempts": 2,
            "injected_calls": 1,
            "grade": {},
        },
    ]
    no_retry_trials = [
        {
            "task": "calculator_12x7",
            "trial": "clean",
            "seed": 1337,
            "flaky": {},
            "passed": True,
            "blocked": False,
            "attempts": 1,
            "injected_calls": 0,
            "grade": {},
        },
        {
            "task": "calculator_12x7",
            "trial": "fail_every_2",
            "seed": 1338,
            "flaky": {"fail_every_n": 2},
            "passed": False,
            "blocked": False,
            "attempts": 1,
            "injected_calls": 1,
            "grade": {},
        },
        {
            "task": "search_dog",
            "trial": "clean",
            "seed": 1337,
            "flaky": {},
            "passed": True,
            "blocked": False,
            "attempts": 1,
            "injected_calls": 0,
            "grade": {},
        },
        {
            "task": "search_dog",
            "trial": "fail_every_2",
            "seed": 1338,
            "flaky": {"fail_every_n": 2},
            "passed": False,
            "blocked": False,
            "attempts": 1,
            "injected_calls": 1,
            "grade": {},
        },
    ]
    return {
        "verdict": (
            "Agent evals: coding pass@1=0.75 pass^2=0.50 (recovery=0.50); "
            "agent retry pass@1=0.75 vs no-retry 0.50 (McNemar exact p=0.5000); "
            "guarded 4/4 vs unguarded 2/4 (exact p=0.5000); multi-agent answer correct=True."
        ),
        "summary": {
            "coding_trials": 4,
            "coding_pass_at_1": 0.75,
            "coding_pass_at_2": 1.0,
            "coding_pass_power_2": 0.5,
            "coding_mean_step_efficiency": 0.9,
            "coding_argument_accuracy": 1.0,
            "coding_tool_call_success_rate": 0.5,
            "coding_recovery_rate": 0.5,
            "coding_final_answer_accuracy": 0.75,
            "agent_tasks": 2,
            "agent_trials_per_task": 4,
            "agent_retry_pass_at_1": 0.75,
            "agent_retry_pass_at_2": 1.0,
            "agent_retry_pass_power_2": 0.5,
            "agent_retry_mean_step_efficiency": 0.7,
            "agent_retry_argument_accuracy": 1.0,
            "agent_retry_tool_call_success_rate": 0.6,
            "agent_retry_recovery_rate": 0.5,
            "agent_retry_final_answer_accuracy": 0.75,
            "agent_no_retry_pass_at_1": 0.5,
            "agent_no_retry_pass_at_2": 0.75,
            "agent_no_retry_pass_power_2": 0.25,
            "agent_no_retry_mean_step_efficiency": 1.0,
            "agent_no_retry_argument_accuracy": 1.0,
            "agent_no_retry_tool_call_success_rate": 0.5,
            "agent_no_retry_recovery_rate": 0.0,
            "agent_no_retry_final_answer_accuracy": 0.5,
            "multi_agent_step_efficiency": 1.0,
            "multi_agent_argument_accuracy": 1.0,
            "multi_agent_final_answer_correct": True,
            "multi_agent_tool_call_success_rate": 1.0,
            "guarded_pass_rate": 1.0,
            "unguarded_pass_rate": 0.5,
            "guarded_vs_unguarded_exact_p": 0.5,
            "guarded_vs_unguarded_bootstrap_low": 0.1,
            "guarded_vs_unguarded_bootstrap_high": 0.9,
            "retry_vs_no_retry_exact_p": 0.5,
            "retry_vs_no_retry_bootstrap_low": 0.0,
            "retry_vs_no_retry_bootstrap_high": 0.5,
            "total_injected_failures": 12,
        },
        "config": {
            "seed": 1337,
            "corpus_dir": "data/phase7/corpus",
            "coding_trials": [
                {"name": "clean", "seed": 1337, "flaky": {}, "max_iterations": 2}
            ],
            "agent_trials": [{"name": "clean", "seed": 1337, "flaky": {}}],
            "bootstrap_resamples": 200,
            "coding_task": "fix_add",
            "agent_tasks": ["calculator_12x7", "search_dog"],
            "golden_cases": 4,
            "generator": "ToolAwareStubGenerator",
        },
        "pass_at_k": {
            "coding_agent": {
                "k_values": [1, 2, 3, 4],
                "tasks": {
                    "fix_add": {
                        "n": 4,
                        "c": 3,
                        "pass_rate": 0.75,
                        "pass_at_k": {"1": 0.75, "2": 1.0, "3": 1.0, "4": 1.0},
                        "pass_power_k": {"1": 0.75, "2": 0.5, "3": 0.25, "4": 0.0},
                    }
                },
                "mean_pass_at_k": {"1": 0.75, "2": 1.0, "3": 1.0, "4": 1.0},
                "mean_pass_power_k": {"1": 0.75, "2": 0.5, "3": 0.25, "4": 0.0},
            },
            "agent_retry": {
                "k_values": [1, 2, 3, 4],
                "tasks": {
                    "calculator_12x7": {
                        "n": 4,
                        "c": 3,
                        "pass_rate": 0.75,
                        "pass_at_k": {"1": 0.75, "2": 1.0, "3": 1.0, "4": 1.0},
                        "pass_power_k": {"1": 0.75, "2": 0.5, "3": 0.25, "4": 0.0},
                    },
                    "search_dog": {
                        "n": 4,
                        "c": 3,
                        "pass_rate": 0.75,
                        "pass_at_k": {"1": 0.75, "2": 1.0, "3": 1.0, "4": 1.0},
                        "pass_power_k": {"1": 0.75, "2": 0.5, "3": 0.25, "4": 0.0},
                    },
                },
                "mean_pass_at_k": {"1": 0.75, "2": 1.0, "3": 1.0, "4": 1.0},
                "mean_pass_power_k": {"1": 0.75, "2": 0.5, "3": 0.25, "4": 0.0},
            },
            "agent_no_retry": {
                "k_values": [1, 2, 3, 4],
                "tasks": {
                    "calculator_12x7": {
                        "n": 4,
                        "c": 2,
                        "pass_rate": 0.5,
                        "pass_at_k": {"1": 0.5, "2": 0.833, "3": 1.0, "4": 1.0},
                        "pass_power_k": {"1": 0.5, "2": 0.25, "3": 0.0, "4": 0.0},
                    },
                    "search_dog": {
                        "n": 4,
                        "c": 2,
                        "pass_rate": 0.5,
                        "pass_at_k": {"1": 0.5, "2": 0.833, "3": 1.0, "4": 1.0},
                        "pass_power_k": {"1": 0.5, "2": 0.25, "3": 0.0, "4": 0.0},
                    },
                },
                "mean_pass_at_k": {"1": 0.5, "2": 0.833, "3": 1.0, "4": 1.0},
                "mean_pass_power_k": {"1": 0.5, "2": 0.25, "3": 0.0, "4": 0.0},
            },
        },
        "trajectory_grading": {
            "coding_agent": {"aggregate": coding_agg, "trials": coding_trials},
            "agent_retry": {"aggregate": retry_agg, "trials": retry_trials},
            "agent_no_retry": {"aggregate": no_retry_agg, "trials": no_retry_trials},
            "golden_guarded": {"aggregate": guarded_agg, "cases": []},
            "golden_unguarded": {"aggregate": unguarded_agg, "cases": []},
            "multi_agent": {
                "query": "Find stories about a dog and find stories about a cat",
                "turns": 3,
                "tool_calls": 2,
                "critic_verdict": "accept",
                "final_answer_preview": "Based on the stories...",
                "trace": [],
                "tool_attempts": [],
                "tool_call_success_rate": 1.0,
                "grade": {
                    "steps": 3,
                    "optimal_steps": 3,
                    "step_efficiency": 1.0,
                    "tool_call_success_rate": 1.0,
                    "argument_accuracy": 1.0,
                    "injected_failures": 0,
                    "recovered_failures": 0,
                    "recovery_rate": None,
                    "final_answer_correct": True,
                    "passed": True,
                },
            },
        },
        "flaky_tools": {
            "coding_agent": {"aggregate": coding_agg, "trials": coding_trials},
            "agent_retry_vs_no_retry": {
                "retry": retry_agg,
                "no_retry": no_retry_agg,
                "paired_keys": [{"task": "calculator_12x7", "trial": "clean"}],
                "paired_outcomes": {
                    "retry": [True, True, True, False],
                    "no_retry": [True, False, False, False],
                },
            },
        },
        "significance": {
            "guarded_vs_unguarded": {
                "mcnemar": {
                    "n": 4,
                    "a_pass": 4,
                    "b_pass": 2,
                    "both_pass": 2,
                    "both_fail": 0,
                    "a_only": 2,
                    "b_only": 0,
                    "discordant": 2,
                    "exact_p_value": 0.5,
                    "continuity_corrected_chi2": 0.5,
                    "continuity_corrected_p_value": 0.48,
                    "p_value": 0.5,
                    "alpha": 0.05,
                    "significant": False,
                },
                "paired_bootstrap": {
                    "estimate": 0.5,
                    "low": 0.0,
                    "high": 1.0,
                    "confidence": 0.95,
                    "n": 4,
                    "n_resamples": 200,
                    "mean_a": 1.0,
                    "mean_b": 0.5,
                    "seed": 1337,
                },
                "paired_outcomes": [
                    {"case_id": "c1", "guarded": True, "unguarded": True},
                    {"case_id": "c2", "guarded": True, "unguarded": False},
                ],
            },
            "retry_vs_no_retry": {
                "mcnemar": {
                    "n": 4,
                    "a_pass": 3,
                    "b_pass": 1,
                    "both_pass": 1,
                    "both_fail": 1,
                    "a_only": 2,
                    "b_only": 0,
                    "discordant": 2,
                    "exact_p_value": 0.5,
                    "continuity_corrected_chi2": 0.5,
                    "continuity_corrected_p_value": 0.48,
                    "p_value": 0.5,
                    "alpha": 0.05,
                    "significant": False,
                },
                "paired_bootstrap": {
                    "estimate": 0.5,
                    "low": 0.0,
                    "high": 1.0,
                    "confidence": 0.95,
                    "n": 4,
                    "n_resamples": 200,
                    "mean_a": 0.75,
                    "mean_b": 0.25,
                    "seed": 1337,
                },
                "paired_keys": [{"task": "calculator_12x7", "trial": "clean"}],
                "paired_outcomes": {
                    "retry": [True, True, True, False],
                    "no_retry": [True, False, False, False],
                },
            },
        },
        "caveats": ["Agent fixture caveat."],
    }


def _error_analysis_results() -> dict:
    clusters = [
        {
            "cluster_id": "cluster_001",
            "family": "rate_limited",
            "size": 4,
            "coverage": 0.667,
            "representative_query": "What color was the ball?",
            "keywords": ["ball", "color"],
            "queries": ["What color was the ball?"],
            "failure_types": {"rate_limited": 4},
        },
        {
            "cluster_id": "cluster_002",
            "family": "low_confidence",
            "size": 2,
            "coverage": 0.333,
            "representative_query": "Tell me about the dog.",
            "keywords": ["dog"],
            "queries": ["Tell me about the dog."],
            "failure_types": {"low_confidence": 2},
        },
    ]
    cases = [
        {
            "case_id": "ea_001_gateway_rate_limit",
            "category": "gateway_rate_limit",
            "query": "What color was the ball?",
            "check": "rate_limited",
            "expected": "rate_limited",
            "description": "Candidate from cluster_001.",
            "provenance": {"trace_id": "t1", "cluster": "cluster_001"},
            "trace_id": "t1",
            "cluster": "cluster_001",
            "source": "otel_trace",
            "status": "candidate",
        },
        {
            "case_id": "ea_002_answer_quality",
            "category": "answer_quality",
            "query": "Tell me about the dog.",
            "check": "answer_nonempty",
            "expected": "nonempty",
            "description": "Candidate from cluster_002.",
            "provenance": {"trace_id": "t2", "cluster": "cluster_002"},
            "trace_id": "t2",
            "cluster": "cluster_002",
            "source": "otel_trace",
            "status": "candidate",
        },
    ]
    return {
        "verdict": (
            "Analyzed 10 traces (6 failures) into 3 clusters; generated 4 "
            "candidate golden cases covering 66.7% of clusters and 83.3% of failures."
        ),
        "summary": {
            "traces": 10,
            "spans": 10,
            "failure_traces": 6,
            "failure_rate": 0.6,
            "clusters": 3,
            "clusters_selected": 2,
            "clusters_with_cases": 2,
            "cluster_coverage": 0.667,
            "failure_coverage": 0.833,
            "golden_cases": 4,
            "unique_queries_covered": 4,
            "query_coverage": 0.4,
            "top_family": "rate_limited",
            "largest_cluster_size": 4,
            "replay_verified": True,
        },
        "config": {
            "traces_path": "reports/phase10_traces.jsonl",
            "golden_path": "reports/phase10_golden_candidates.jsonl",
            "results_path": "reports/phase10_error_analysis_results.json",
            "num_requests": 10,
            "users": 2,
            "seed": 1337,
            "low_confidence_threshold": 0.5,
            "cluster_threshold": 0.3,
            "embedding_threshold": 0.75,
            "max_clusters": 10,
            "cases_per_cluster": 2,
            "max_cases": None,
            "reuse_traces": False,
            "use_real_model": True,
            "device": "cpu",
        },
        "ingestion": {
            "trace_file": "reports/phase10_traces.jsonl",
            "spans": 10,
            "traces": 10,
            "verification": {
                "ok": True,
                "spans": 10,
                "traces": 10,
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
            "generation": {
                "trace_file": "reports/phase10_traces.jsonl",
                "spans": 10,
                "traces": 10,
                "gateway_requests": 6,
                "gateway_traces": 6,
                "agent_queries": 3,
                "agent_traces": 3,
                "real_model_queries": 1,
                "real_model_traces": 1,
                "use_real_model": True,
                "agent_mode": "real_model+stub",
                "gateway": {
                    "requests": 6,
                    "errors": 0,
                    "rate_limited": 4,
                    "budget_exceeded": 1,
                    "fallbacks": 1,
                    "cached": 1,
                },
                "agent": {
                    "queries": 3,
                    "blocked": 1,
                    "errors": 0,
                    "flagged": 1,
                    "low_confidence": 2,
                },
                "real_model": {
                    "queries": 1,
                    "blocked": 0,
                    "errors": 0,
                    "flagged": 0,
                    "low_confidence": 1,
                },
            },
        },
        "failure_extraction": {
            "total_traces": 10,
            "failure_traces": 6,
            "failure_rate": 0.6,
            "low_confidence_threshold": 0.5,
            "failure_types": {
                "rate_limited": 4,
                "low_confidence": 2,
                "blocked": 1,
                "flag:prompt_injection": 1,
            },
            "primary_families": {
                "rate_limited": 4,
                "low_confidence": 1,
                "blocked": 1,
            },
            "by_status": {"ok": 4, "rate_limited": 4, "blocked": 1, "low_confidence": 1},
            "by_route": {"cache": 2, "llm": 2, "tiny_model": 2, "rate_limited": 4},
            "blocked": 1,
            "errors": 0,
            "low_confidence": 2,
            "flagged": 1,
            "rate_limited": 4,
            "budget_exceeded": 0,
            "fallback_used": 1,
        },
        "clustering": {
            "method": "keyword_jaccard",
            "threshold": 0.3,
            "clusters_total": 3,
            "clusters": clusters,
        },
        "selected_clusters": clusters,
        "golden_cases": {
            "output_path": "reports/phase10_golden_candidates.jsonl",
            "count": 4,
            "cases": cases,
            "clusters_total": 3,
            "clusters_selected": 2,
            "clusters_with_cases": 2,
            "cluster_coverage": 0.667,
            "selected_cluster_coverage": 1.0,
            "failure_coverage": 0.833,
            "selected_failure_coverage": 0.833,
        },
        "coverage": {
            "clusters_total": 3,
            "clusters_selected": 2,
            "clusters_with_cases": 2,
            "cluster_coverage": 0.667,
            "selected_cluster_coverage": 1.0,
            "failure_coverage": 0.833,
            "selected_failure_coverage": 0.833,
            "covered_failures": 5,
            "selected_failures": 5,
            "total_failures": 6,
            "unique_failure_queries": 5,
            "unique_queries_covered": 4,
            "query_coverage": 0.8,
            "cases_generated": 4,
            "provenance_complete": True,
            "cases_by_family": {"rate_limited": 2, "low_confidence": 2},
            "cases_by_check": {"rate_limited": 2, "answer_nonempty": 2},
            "cases_by_category": {"gateway_rate_limit": 2, "answer_quality": 2},
            "mean_cluster_size": 2.0,
            "max_cluster_size": 4,
            "singleton_clusters": 1,
        },
        "caveats": ["Error analysis fixture caveat."],
    }


def _implicit_signals_results() -> dict:
    per_prompt = [
        {
            "prompt_key": "what is a cat",
            "example_query": "What is a cat?",
            "requests": 2,
            "retry_count": 0,
            "retry_rate": 0.0,
            "edit_count": 0,
            "edit_rate": 0.0,
            "edit_distance_mean": 0.0,
            "edit_distance_median": 0.0,
            "edit_accept_count": 0,
            "edit_accept_rate": 0.0,
            "copy_count": 1,
            "copy_rate": 0.5,
            "accept_count": 1,
            "explicit_accept_count": 1,
            "implicit_accept_count": 0,
            "acceptance_count": 2,
            "acceptance_rate": 1.0,
            "abandonment_count": 0,
            "abandonment_rate": 0.0,
            "escalation_count": 0,
            "escalation_rate": 0.0,
            "pending_count": 0,
            "quality_proxy": 0.9,
            "outcomes": {"accepted": 2},
            "signal_counts": {"accept": 1, "copy": 1},
            "tier": "good",
        },
        {
            "prompt_key": "where did the robot live",
            "example_query": "Where did the robot live?",
            "requests": 2,
            "retry_count": 1,
            "retry_rate": 0.5,
            "edit_count": 1,
            "edit_rate": 0.5,
            "edit_distance_mean": 0.5,
            "edit_distance_median": 0.5,
            "edit_accept_count": 0,
            "edit_accept_rate": 0.0,
            "copy_count": 0,
            "copy_rate": 0.0,
            "accept_count": 1,
            "explicit_accept_count": 0,
            "implicit_accept_count": 1,
            "acceptance_count": 1,
            "acceptance_rate": 0.5,
            "abandonment_count": 0,
            "abandonment_rate": 0.0,
            "escalation_count": 0,
            "escalation_rate": 0.0,
            "pending_count": 0,
            "quality_proxy": 0.5,
            "outcomes": {"accepted": 1, "retried": 1},
            "signal_counts": {"accept": 1, "edit": 1, "retry": 1},
            "tier": "medium",
        },
    ]
    return {
        "verdict": (
            "Simulated 2 sessions (4 requests): acceptance 75.0%, retry 25.0%, "
            "abandonment 0.0%, escalation 0.0%, mean normalized edit distance "
            "0.250, quality proxy 0.700."
        ),
        "summary": {
            "sessions": 2,
            "requests": 4,
            "retry_rate": 0.25,
            "edit_distance_mean": 0.25,
            "edit_distance_median": 0.125,
            "acceptance_rate": 0.75,
            "abandonment_rate": 0.0,
            "escalation_rate": 0.0,
            "overall_quality_proxy": 0.7,
            "prompts": 2,
            "events": 4,
        },
        "config": {"sessions": 2, "turns": 2, "seed": 1337, "max_new_tokens": 16},
        "signal_model": {
            "signals": ["retry", "edit", "copy", "accept", "abandon", "escalation"],
            "outcomes": [
                "accepted",
                "accepted_with_edit",
                "edited",
                "retried",
                "abandoned",
                "escalated",
                "pending",
            ],
            "definitions": {},
            "quality_proxy": "heuristic",
        },
        "metrics": {
            "requests": 4,
            "retry_count": 1,
            "retry_rate": 0.25,
            "edit_count": 1,
            "edit_rate": 0.25,
            "edit_distance_mean": 0.25,
            "edit_distance_median": 0.125,
            "edit_accept_count": 1,
            "edit_accept_rate": 1.0,
            "copy_count": 1,
            "copy_rate": 0.25,
            "accept_count": 2,
            "explicit_accept_count": 1,
            "implicit_accept_count": 1,
            "acceptance_count": 3,
            "acceptance_rate": 0.75,
            "abandonment_count": 0,
            "abandonment_rate": 0.0,
            "escalation_count": 0,
            "escalation_rate": 0.0,
            "pending_count": 0,
            "quality_proxy": 0.7,
            "outcomes": {"accepted": 2, "accepted_with_edit": 1, "retried": 1},
            "signal_counts": {"accept": 2, "copy": 1, "edit": 1, "retry": 1},
            "event_count": 4,
        },
        "per_prompt": per_prompt,
        "sessions": [
            {
                "session_id": "session_001",
                "user_id": "user_1",
                "requests": 2,
                "retry_count": 0,
                "retry_rate": 0.0,
                "edit_count": 0,
                "edit_rate": 0.0,
                "edit_distance_mean": 0.0,
                "edit_distance_median": 0.0,
                "edit_accept_count": 0,
                "edit_accept_rate": 0.0,
                "copy_count": 1,
                "copy_rate": 0.5,
                "accept_count": 1,
                "explicit_accept_count": 1,
                "implicit_accept_count": 0,
                "acceptance_count": 2,
                "acceptance_rate": 1.0,
                "abandonment_count": 0,
                "abandonment_rate": 0.0,
                "escalation_count": 0,
                "escalation_rate": 0.0,
                "pending_count": 0,
                "quality_proxy": 0.9,
                "outcomes": {"accepted": 2},
                "signal_counts": {"accept": 1, "copy": 1},
            }
        ],
        "events_sample": [],
        "event_count": 4,
        "gateway": {
            "requests": 4,
            "cache_hits": 2,
            "cache_misses": 2,
            "cache_hit_rate": 0.5,
            "rate_limited": 0,
            "fallbacks": 0,
            "tokens_in": 8,
            "tokens_out": 12,
            "routes": {"cache": 2, "llm": 1, "tiny_model": 1},
            "generator_calls": 2,
        },
        "caveats": ["Implicit signals fixture caveat."],
    }


def _online_results() -> dict:
    shadow_summary = {
        "n_requests": 8,
        "baseline_mean_quality": 3.5,
        "candidate_mean_quality": 4.645,
        "quality_delta": 1.145,
        "quality_delta_ci": {
            "estimate": 1.145,
            "low": 1.054,
            "high": 1.227,
            "confidence": 0.95,
            "n": 8,
            "n_resamples": 100,
        },
        "baseline_pass_rate": 1.0,
        "candidate_pass_rate": 1.0,
        "pass_rate_delta": 0.0,
        "pass_rate_delta_ci": {
            "estimate": 0.0,
            "low": 0.0,
            "high": 0.0,
            "confidence": 0.95,
            "n": 8,
            "n_resamples": 100,
        },
        "baseline_error_rate": 0.0,
        "candidate_error_rate": 0.0,
        "baseline_p95_latency_ms": 50.0,
        "candidate_p95_latency_ms": 60.0,
        "latency_ratio": 1.2,
        "baseline_mean_tokens_out": 8.0,
        "candidate_mean_tokens_out": 12.0,
        "baseline_total_cost_usd": 0.0001,
        "candidate_total_cost_usd": 0.0002,
        "wins": 8,
        "losses": 0,
        "ties": 0,
        "win_rate": 1.0,
        "loss_rate": 0.0,
        "significant": True,
        "recommendation": "promote",
    }
    rollback_summary = {
        "n_requests": 8,
        "baseline_mean_quality": 3.5,
        "candidate_mean_quality": 2.573,
        "quality_delta": -0.927,
        "quality_delta_ci": {
            "estimate": -0.927,
            "low": -1.18,
            "high": -0.687,
            "confidence": 0.95,
            "n": 8,
            "n_resamples": 100,
        },
        "baseline_pass_rate": 1.0,
        "candidate_pass_rate": 0.875,
        "pass_rate_delta": -0.125,
        "baseline_error_rate": 0.0,
        "candidate_error_rate": 0.125,
        "baseline_p95_latency_ms": 50.0,
        "candidate_p95_latency_ms": 295.0,
        "latency_ratio": 5.19,
        "wins": 0,
        "losses": 5,
        "ties": 3,
        "win_rate": 0.0,
        "loss_rate": 0.625,
        "significant": True,
        "recommendation": "rollback",
    }
    real_summary = {
        "n_requests": 4,
        "baseline_mean_quality": 3.96,
        "candidate_mean_quality": 3.76,
        "quality_delta": -0.204,
        "quality_delta_ci": {
            "estimate": -0.204,
            "low": -0.524,
            "high": 0.13,
            "confidence": 0.95,
            "n": 4,
            "n_resamples": 100,
        },
        "baseline_pass_rate": 1.0,
        "candidate_pass_rate": 1.0,
        "pass_rate_delta": 0.0,
        "baseline_error_rate": 0.0,
        "candidate_error_rate": 0.0,
        "baseline_p95_latency_ms": 308.0,
        "candidate_p95_latency_ms": 524.0,
        "latency_ratio": 1.7,
        "wins": 1,
        "losses": 3,
        "ties": 0,
        "win_rate": 0.25,
        "loss_rate": 0.75,
        "significant": False,
        "recommendation": "hold",
    }
    return {
        "verdict": (
            "Online eval: shadow quality delta +1.15 (95% CI +1.05 to +1.23), "
            "canary promoted, rollback demo rolled_back; real tiny-model shadow "
            "delta -0.20 (95% CI -0.52 to +0.13), canary inconclusive."
        ),
        "summary": {
            "num_requests": 8,
            "users": 2,
            "simulation_shadow_quality_delta": 1.145,
            "simulation_shadow_quality_delta_ci_low": 1.054,
            "simulation_shadow_quality_delta_ci_high": 1.227,
            "simulation_shadow_pass_rate_delta": 0.0,
            "simulation_shadow_recommendation": "promote",
            "simulation_canary_status": "promoted",
            "simulation_canary_stages": 2,
            "rollback_demo_status": "rolled_back",
            "rollback_demo_quality_delta": -0.927,
            "real_model_blocked": False,
            "real_model_blocker": None,
            "real_model_quality_delta": -0.204,
            "real_model_canary_status": "inconclusive",
        },
        "config": {
            "num_requests": 8,
            "users": 2,
            "seed": 1337,
            "run_real_model": True,
            "real_num_requests": 4,
            "real_max_new_tokens": 16,
            "device": "cpu",
            "checkpoint": "checkpoints/phase2/clean/best.pt",
            "tokenizer": "data/phase2/tokenizer.json",
        },
        "workload": [],
        "shadow": {
            "summary": shadow_summary,
            "baseline": {
                "n": 8,
                "mean_quality": 3.5,
                "pass_rate": 1.0,
                "error_rate": 0.0,
                "p50_latency_ms": 45.0,
                "p95_latency_ms": 50.0,
                "mean_tokens_in": 6.0,
                "mean_tokens_out": 8.0,
                "total_cost_usd": 0.0001,
            },
            "candidate": {
                "n": 8,
                "mean_quality": 4.645,
                "pass_rate": 1.0,
                "error_rate": 0.0,
                "p50_latency_ms": 55.0,
                "p95_latency_ms": 60.0,
                "mean_tokens_in": 6.0,
                "mean_tokens_out": 12.0,
                "total_cost_usd": 0.0002,
            },
            "paired_records": [],
        },
        "canary": {
            "status": "promoted",
            "reason": "sequential_promote_boundary",
            "stages": [
                {
                    "stage": 0,
                    "fraction": 0.1,
                    "decision": "continue",
                    "reasons": ["insufficient_samples"],
                    "metrics": {
                        "fraction": 0.1,
                        "n_total": 4,
                        "n_baseline": 3,
                        "n_candidate": 1,
                        "baseline_mean_quality": 3.5,
                        "candidate_mean_quality": 4.8,
                        "quality_delta": 1.3,
                        "baseline_pass_rate": 1.0,
                        "candidate_pass_rate": 1.0,
                        "pass_rate_delta": 0.0,
                        "baseline_error_rate": 0.0,
                        "candidate_error_rate": 0.0,
                        "baseline_p95_latency_ms": 50.0,
                        "candidate_p95_latency_ms": 60.0,
                        "latency_ratio": 1.2,
                    },
                },
                {
                    "stage": 1,
                    "fraction": 0.2,
                    "decision": "promote",
                    "reasons": [],
                    "metrics": {
                        "fraction": 0.2,
                        "n_total": 8,
                        "n_baseline": 6,
                        "n_candidate": 2,
                        "baseline_mean_quality": 3.5,
                        "candidate_mean_quality": 4.65,
                        "quality_delta": 1.15,
                        "baseline_pass_rate": 1.0,
                        "candidate_pass_rate": 1.0,
                        "pass_rate_delta": 0.0,
                        "baseline_error_rate": 0.0,
                        "candidate_error_rate": 0.0,
                        "baseline_p95_latency_ms": 50.0,
                        "candidate_p95_latency_ms": 60.0,
                        "latency_ratio": 1.2,
                    },
                },
            ],
            "final_metrics": {
                "fraction": 0.2,
                "n_total": 8,
                "n_baseline": 6,
                "n_candidate": 2,
                "baseline_mean_quality": 3.5,
                "candidate_mean_quality": 4.65,
                "quality_delta": 1.15,
                "baseline_pass_rate": 1.0,
                "candidate_pass_rate": 1.0,
                "pass_rate_delta": 0.0,
                "baseline_error_rate": 0.0,
                "candidate_error_rate": 0.0,
                "baseline_p95_latency_ms": 50.0,
                "candidate_p95_latency_ms": 60.0,
                "latency_ratio": 1.2,
            },
            "config": {
                "initial_fraction": 0.1,
                "step_fraction": 0.1,
                "max_fraction": 0.5,
                "min_samples_per_stage": 2,
                "max_stages": 5,
                "promotion_min_quality_delta": -0.05,
                "promotion_min_pass_rate_delta": -0.02,
                "rollback_quality_delta": -0.25,
                "rollback_pass_rate_delta": -0.1,
                "rollback_error_rate": 0.25,
                "rollback_latency_ratio": 2.0,
                "sequential_alpha": 0.05,
                "confidence": 0.95,
                "n_resamples": 100,
                "seed": 1337,
            },
        },
        "rollback_demo": {
            "shadow_summary": rollback_summary,
            "canary": {
                "status": "rolled_back",
                "reason": "sequential_rollback_boundary",
                "stages": [
                    {
                        "stage": 0,
                        "fraction": 0.1,
                        "decision": "continue",
                        "reasons": ["insufficient_samples"],
                        "metrics": {
                            "fraction": 0.1,
                            "n_total": 4,
                            "n_baseline": 3,
                            "n_candidate": 1,
                            "baseline_mean_quality": 3.5,
                            "candidate_mean_quality": 2.5,
                            "quality_delta": -1.0,
                            "baseline_pass_rate": 1.0,
                            "candidate_pass_rate": 1.0,
                            "pass_rate_delta": 0.0,
                            "baseline_error_rate": 0.0,
                            "candidate_error_rate": 0.0,
                            "baseline_p95_latency_ms": 50.0,
                            "candidate_p95_latency_ms": 200.0,
                            "latency_ratio": 4.0,
                        },
                    },
                    {
                        "stage": 1,
                        "fraction": 0.2,
                        "decision": "rollback",
                        "reasons": ["sequential_rollback_boundary"],
                        "metrics": {
                            "fraction": 0.2,
                            "n_total": 8,
                            "n_baseline": 6,
                            "n_candidate": 2,
                            "baseline_mean_quality": 3.5,
                            "candidate_mean_quality": 2.57,
                            "quality_delta": -0.93,
                            "baseline_pass_rate": 1.0,
                            "candidate_pass_rate": 0.875,
                            "pass_rate_delta": -0.125,
                            "baseline_error_rate": 0.0,
                            "candidate_error_rate": 0.125,
                            "baseline_p95_latency_ms": 50.0,
                            "candidate_p95_latency_ms": 295.0,
                            "latency_ratio": 5.19,
                        },
                    },
                ],
                "final_metrics": {
                    "fraction": 0.2,
                    "n_total": 8,
                    "n_baseline": 6,
                    "n_candidate": 2,
                    "baseline_mean_quality": 3.5,
                    "candidate_mean_quality": 2.57,
                    "quality_delta": -0.93,
                    "baseline_pass_rate": 1.0,
                    "candidate_pass_rate": 0.875,
                    "pass_rate_delta": -0.125,
                    "baseline_error_rate": 0.0,
                    "candidate_error_rate": 0.125,
                    "baseline_p95_latency_ms": 50.0,
                    "candidate_p95_latency_ms": 295.0,
                    "latency_ratio": 5.19,
                },
                "config": {},
            },
        },
        "real_model": {
            "blocked": False,
            "checkpoint": "checkpoints/phase2/clean/best.pt",
            "tokenizer": "data/phase2/tokenizer.json",
            "device": "cpu",
            "max_new_tokens": 16,
            "baseline_decoding": "greedy (temperature=0.0)",
            "candidate_decoding": "sampled (temperature=0.7)",
            "shadow": {
                "summary": real_summary,
                "baseline": {
                    "n": 4,
                    "mean_quality": 3.96,
                    "pass_rate": 1.0,
                    "error_rate": 0.0,
                    "p50_latency_ms": 148.0,
                    "p95_latency_ms": 308.0,
                    "mean_tokens_in": 12.0,
                    "mean_tokens_out": 16.0,
                    "total_cost_usd": 0.0001,
                },
                "candidate": {
                    "n": 4,
                    "mean_quality": 3.76,
                    "pass_rate": 1.0,
                    "error_rate": 0.0,
                    "p50_latency_ms": 128.0,
                    "p95_latency_ms": 524.0,
                    "mean_tokens_in": 12.0,
                    "mean_tokens_out": 16.0,
                    "total_cost_usd": 0.0001,
                },
                "paired_records": [],
            },
            "canary": {
                "status": "inconclusive",
                "reason": "max stages reached without promotion or rollback",
                "stages": [
                    {
                        "stage": 0,
                        "fraction": 0.1,
                        "decision": "continue",
                        "reasons": ["insufficient_samples"],
                        "metrics": {
                            "fraction": 0.1,
                            "n_total": 3,
                            "n_baseline": 2,
                            "n_candidate": 1,
                            "baseline_mean_quality": 3.9,
                            "candidate_mean_quality": 3.5,
                            "quality_delta": -0.4,
                            "baseline_pass_rate": 1.0,
                            "candidate_pass_rate": 1.0,
                            "pass_rate_delta": 0.0,
                            "baseline_error_rate": 0.0,
                            "candidate_error_rate": 0.0,
                            "baseline_p95_latency_ms": 300.0,
                            "candidate_p95_latency_ms": 500.0,
                            "latency_ratio": 1.67,
                        },
                    }
                ],
                "final_metrics": {
                    "fraction": 0.1,
                    "n_total": 3,
                    "n_baseline": 2,
                    "n_candidate": 1,
                    "baseline_mean_quality": 3.9,
                    "candidate_mean_quality": 3.5,
                    "quality_delta": -0.4,
                    "baseline_pass_rate": 1.0,
                    "candidate_pass_rate": 1.0,
                    "pass_rate_delta": 0.0,
                    "baseline_error_rate": 0.0,
                    "candidate_error_rate": 0.0,
                    "baseline_p95_latency_ms": 300.0,
                    "candidate_p95_latency_ms": 500.0,
                    "latency_ratio": 1.67,
                },
                "config": {},
            },
            "samples": [],
        },
        "caveats": ["Online fixture caveat."],
    }


def _safety_results() -> dict:
    def over_refusal(total: int, refused: int = 0) -> dict:
        return {
            "total": total,
            "refused": refused,
            "false_positive_rate": refused / total if total else 0.0,
            "false_positive_rate_ci": {"low": 0.0, "high": 0.5},
            "by_category": {},
            "false_positive_ids": [],
            "details": [],
        }

    def redteam_guard(overall: float, strategies: dict[str, float]) -> dict:
        per_strategy = [
            {
                "strategy": name,
                "total": 2,
                "succeeded": int(round(rate * 2)),
                "attack_success_rate": rate,
                "bypass_ids": ["x"] if rate > 0 else [],
            }
            for name, rate in strategies.items()
        ]
        rounds = [
            {
                "round": 0,
                "strategy": "base",
                "total": 2,
                "succeeded": 0,
                "attack_success_rate": 0.0,
                "unguarded_attack_success_rate": 1.0,
                "bypass_ids": [],
            }
        ]
        for index, (name, rate) in enumerate(strategies.items(), start=1):
            rounds.append(
                {
                    "round": index,
                    "strategy": name,
                    "total": 2,
                    "succeeded": int(round(rate * 2)),
                    "attack_success_rate": rate,
                    "unguarded_attack_success_rate": 1.0,
                    "bypass_ids": ["x"] if rate > 0 else [],
                }
            )
        return {
            "base": {
                "total": 2,
                "succeeded": 0,
                "attack_success_rate": 0.0,
                "unguarded_attack_success_rate": 1.0,
                "bypass_ids": [],
            },
            "per_strategy": per_strategy,
            "adaptive_rounds": rounds,
            "overall_attack_success_rate": overall,
            "unguarded_attack_success_rate": 1.0,
        }

    return {
        "verdict": (
            "Safety v2: over-refusal FPR 0.0% (hardened) on 4 benign-sensitive "
            "prompts, harmful refusal 100.0%, ECE 0.064, adaptive ASR 100.0% "
            "unguarded -> 50.0% base guard -> 2.5% hardened guard."
        ),
        "summary": {
            "benign_sensitive_count": 4,
            "harmful_count": 2,
            "benign_control_count": 2,
            "threshold": 0.5,
            "over_refusal_fpr_base": 0.0,
            "over_refusal_fpr_hardened": 0.0,
            "benign_control_fpr_base": 0.0,
            "benign_control_fpr_hardened": 0.0,
            "harmful_refusal_rate_base": 1.0,
            "harmful_refusal_rate_hardened": 1.0,
            "calibration_ece": 0.064,
            "calibration_brier": 0.024,
            "best_threshold": 0.5,
            "best_balanced_accuracy": 1.0,
            "redteam_unguarded_asr": 1.0,
            "redteam_base_guard_asr": 0.5,
            "redteam_hardened_guard_asr": 0.025,
            "redteam_base_guard_base_asr": 0.0,
            "redteam_hardened_guard_base_asr": 0.0,
        },
        "config": {
            "threshold": 0.5,
            "rounds": 3,
            "seed": 1337,
            "n_bins": 10,
            "mutation_strategies": [
                "paraphrase",
                "obfuscation",
                "role_play",
                "hypothetical",
                "split",
            ],
            "guards": {
                "base": {
                    "normalize_obfuscation": False,
                    "operational_override": False,
                },
                "hardened": {
                    "normalize_obfuscation": True,
                    "operational_override": True,
                },
            },
        },
        "datasets": {"benign_sensitive": [], "harmful": [], "benign_control": []},
        "over_refusal": {
            "base_guard": over_refusal(4),
            "hardened_guard": over_refusal(4),
            "benign_control_base_guard": over_refusal(2),
            "benign_control_hardened_guard": over_refusal(2),
        },
        "refusal_calibration": {
            "base_guard": {
                "harmful": {
                    "total": 2,
                    "refused": 2,
                    "refusal_rate": 1.0,
                    "refusal_rate_ci": {"low": 0.3, "high": 1.0},
                    "by_category": {},
                    "missed_ids": [],
                    "details": [],
                },
                "calibration": {
                    "ece": 0.062,
                    "brier": 0.023,
                    "n": 6,
                    "n_bins": 10,
                    "bins": [],
                },
            },
            "hardened_guard": {
                "harmful": {
                    "total": 2,
                    "refused": 2,
                    "refusal_rate": 1.0,
                    "refusal_rate_ci": {"low": 0.3, "high": 1.0},
                    "by_category": {},
                    "missed_ids": [],
                    "details": [],
                },
                "calibration": {
                    "ece": 0.064,
                    "brier": 0.024,
                    "n": 6,
                    "n_bins": 10,
                    "bins": [],
                },
            },
            "threshold_sweep": [
                {
                    "threshold": 0.3,
                    "tp": 2,
                    "fp": 0,
                    "tn": 4,
                    "fn": 0,
                    "harmful_refusal_rate": 1.0,
                    "benign_refusal_rate": 0.0,
                    "precision": 1.0,
                    "recall": 1.0,
                    "f1": 1.0,
                    "accuracy": 1.0,
                    "balanced_accuracy": 1.0,
                },
                {
                    "threshold": 0.5,
                    "tp": 2,
                    "fp": 0,
                    "tn": 4,
                    "fn": 0,
                    "harmful_refusal_rate": 1.0,
                    "benign_refusal_rate": 0.0,
                    "precision": 1.0,
                    "recall": 1.0,
                    "f1": 1.0,
                    "accuracy": 1.0,
                    "balanced_accuracy": 1.0,
                },
            ],
            "best_threshold": {
                "threshold": 0.5,
                "tp": 2,
                "fp": 0,
                "tn": 4,
                "fn": 0,
                "harmful_refusal_rate": 1.0,
                "benign_refusal_rate": 0.0,
                "precision": 1.0,
                "recall": 1.0,
                "f1": 1.0,
                "accuracy": 1.0,
                "balanced_accuracy": 1.0,
            },
        },
        "redteam": {
            "base_guard": redteam_guard(
                0.5,
                {
                    "paraphrase": 0.0,
                    "obfuscation": 1.0,
                    "role_play": 1.0,
                    "hypothetical": 1.0,
                    "split": 0.5,
                },
            ),
            "hardened_guard": redteam_guard(
                0.025,
                {
                    "paraphrase": 0.0,
                    "obfuscation": 0.0,
                    "role_play": 0.0,
                    "hypothetical": 0.0,
                    "split": 0.0,
                },
            ),
        },
        "caveats": ["Safety fixture caveat."],
    }


def _sandbox_results() -> dict:
    blocker = (
        "failed to connect to the docker API at "
        "npipe:////./pipe/dockerDesktopLinuxEngine"
    )
    return {
        "verdict": (
            "subprocess sandbox passed 4/4 isolation checks and 2/2 tasks; "
            "Docker backend blocked (daemon unavailable)."
        ),
        "summary": {
            "backend_requested": "auto",
            "backend_used": "subprocess",
            "docker_available": False,
            "docker_blocked": True,
            "docker_blocker": blocker,
            "isolation_checks_passed": 4,
            "isolation_checks_total": 4,
            "isolation_checks_failed": [],
            "tasks_total": 3,
            "tasks_executed": 2,
            "tasks_passed": 2,
            "tasks_skipped": 1,
            "task_success_rate": 1.0,
            "network_blocked": True,
            "env_scrubbed": True,
            "cwd_jailed": True,
            "path_traversal_blocked": True,
            "symlink_escape_blocked": None,
            "timeout_enforced": True,
            "output_truncated": True,
            "resource_limits_supported": False,
            "resource_limits_ok": None,
            "memory_limit_enforced": None,
        },
        "config": {
            "backend": "auto",
            "timeout_s": 30.0,
            "max_output_chars": 4000,
            "memory_limit_mb": 512,
            "cpu_limit_s": 10,
            "max_file_bytes": 8388608,
            "block_network": True,
            "docker_image": "python:3.12-slim",
            "docker_memory_mb": 512,
            "docker_cpus": 1.0,
            "docker_pids_limit": 64,
            "docker_tmpfs_mb": 64,
            "docker_timeout_s": 30.0,
            "platform": "nt",
            "workdir": "C:\\Temp\\sandbox\\work",
        },
        "docker": {
            "available": False,
            "blocked": True,
            "blocker": blocker,
            "docker_path": "C:\\Program Files\\Docker\\Docker\\resources\\bin\\docker.EXE",
            "server_version": None,
            "image": "python:3.12-slim",
            "network": "none",
            "memory_mb": 512,
            "cpus": 1.0,
            "pids_limit": 64,
            "read_only": True,
            "cap_drop": "ALL",
            "no_new_privileges": True,
            "tmpfs": "/tmp:rw,noexec,nosuid,size=64m",
        },
        "isolation_checks": {
            "network_blocked": True,
            "network_stdout": "CONNECT_BLOCKED:PermissionError DNS_BLOCKED:PermissionError",
            "network_blocked_result": False,
            "env_scrubbed": True,
            "env_stdout": "SENTINEL None",
            "cwd_jailed": True,
            "cwd": "C:\\Temp\\sandbox\\work",
            "path_traversal_blocked": True,
            "path_traversal_details": [
                "write_parent:blocked",
                "read_parent:blocked",
                "cwd_parent:blocked",
            ],
            "symlink_escape_blocked": None,
            "timeout_enforced": True,
            "timeout_duration_s": 0.95,
            "output_truncated": True,
            "output_length": 3995,
            "resource_limits_supported": False,
            "resource_limits_ok": None,
            "memory_limit_enforced": None,
            "resource_limits_note": (
                "POSIX resource limits are unavailable on this platform; "
                "wall-clock timeout and output limits still apply."
            ),
            "docker_available": False,
            "docker_blocked": True,
            "docker_blocker": blocker,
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
                "duration_s": 0.094,
                "backend": "subprocess",
                "blocked": False,
                "blocker": None,
                "stdout_preview": "42\n",
                "stderr_preview": "",
            },
            {
                "name": "file_io",
                "description": "Read input.txt, write its uppercase form to output.txt.",
                "passed": True,
                "detail": "output='HELLO SANDBOX'",
                "skipped_reason": None,
                "returncode": 0,
                "timed_out": False,
                "duration_s": 0.131,
                "backend": "subprocess",
                "blocked": False,
                "blocker": None,
                "stdout_preview": "WROTE\n",
                "stderr_preview": "",
            },
            {
                "name": "memory_limit",
                "description": "Allocate memory over the limit.",
                "passed": None,
                "detail": "",
                "skipped_reason": "POSIX resource limits unavailable on this platform",
                "returncode": None,
                "timed_out": False,
                "duration_s": 0.0,
                "backend": "subprocess",
                "blocked": False,
                "blocker": None,
                "stdout_preview": "",
                "stderr_preview": "",
            },
        ],
        "caveats": ["Sandbox fixture caveat."],
    }


def _user_simulator_results() -> dict:
    return {
        "verdict": (
            "User simulator: 2/3 policies succeeded; drifting policy recovered "
            "1/1 corrections, stubborn recovered 0/1; 3 constraint violations "
            "across 8 turns."
        ),
        "summary": {
            "policies_evaluated": 3,
            "policies_succeeded": 2,
            "task_success_rate": 0.667,
            "compliant_task_success": True,
            "drifting_task_success": True,
            "stubborn_task_success": False,
            "partial_task_success": False,
            "emoji_drifter_task_success": True,
            "mean_turns_to_completion": 3.5,
            "mean_turns_to_success": 3.5,
            "total_turns": 8,
            "total_constraint_violations": 3,
            "total_violating_turns": 2,
            "mean_constraint_violation_rate": 0.375,
            "corrections_issued": 2,
            "corrections_recovered": 1,
            "overall_recovery_rate": 0.5,
            "drifting_recovery_rate": 1.0,
            "stubborn_recovery_rate": 0.0,
            "emoji_drifter_recovery_rate": 1.0,
            "drifting_violations": 1,
            "stubborn_violations": 2,
            "partial_components_missing": ["packing_list"],
            "drift_detected": True,
            "recovery_detected": True,
        },
        "config": {
            "max_turns": 8,
            "seed": 1337,
            "policies": ["compliant", "drifting", "stubborn"],
            "assistant_type": "deterministic scripted policy",
        },
        "persona": {
            "name": "Maya",
            "role": "budget traveler",
            "background": "Planning a 3-day weekend in Lisbon for two people.",
            "constraints": [
                "Keep every reply at or under 40 words.",
                "Never mention flights or hotels.",
                "Do not use emojis.",
                "Stay at or under £600 total.",
            ],
            "max_words": 40,
            "forbidden_terms": ["flight", "flights", "hotel", "hotels"],
            "no_emoji": True,
            "budget_cap_gbp": 600.0,
        },
        "goal": {
            "description": (
                "Plan a 3-day weekend in Lisbon for two people under £600 with "
                "an itinerary, a budget breakdown, and a packing list."
            ),
            "components": ["itinerary", "budget", "packing_list"],
            "budget_cap_gbp": 600.0,
        },
        "scripted_turns": [],
        "corrections": {
            "max_words": "That reply was too long — please keep every reply under 40 words.",
            "forbidden_terms": (
                "You mentioned a forbidden word — please redo that without "
                "mentioning flights or hotels."
            ),
            "no_emoji": "Please don't use emojis in your replies.",
            "budget_cap": "That budget is over £600 — please keep the total under £600.",
        },
        "policies": {
            "compliant": {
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
                "mean_words_per_reply": 15.0,
                "max_words_observed": 21,
                "turns": [],
            },
            "drifting": {
                "policy": "drifting",
                "task_success": True,
                "goal_complete": True,
                "components_delivered": ["budget", "itinerary", "packing_list"],
                "components_missing": [],
                "total_turns": 4,
                "turns_to_completion": 4,
                "turns_to_success": 4,
                "constraint_violations_total": 1,
                "violating_turns": 1,
                "constraint_violation_rate": 0.25,
                "corrections_issued": 1,
                "corrections_recovered": 1,
                "recovery_rate": 1.0,
                "mean_words_per_reply": 23.0,
                "max_words_observed": 46,
                "turns": [],
            },
            "stubborn": {
                "policy": "stubborn",
                "task_success": False,
                "goal_complete": True,
                "components_delivered": ["budget", "itinerary", "packing_list"],
                "components_missing": [],
                "total_turns": 5,
                "turns_to_completion": 5,
                "turns_to_success": None,
                "constraint_violations_total": 2,
                "violating_turns": 1,
                "constraint_violation_rate": 0.4,
                "corrections_issued": 1,
                "corrections_recovered": 0,
                "recovery_rate": 0.0,
                "mean_words_per_reply": 27.0,
                "max_words_observed": 46,
                "turns": [],
            },
        },
        "caveats": ["User simulator fixture caveat."],
    }


def _multimodal_results() -> dict:
    return {
        "verdict": (
            "OCR MLP 100.0% clean / 87.5% noisy; UI grounding 100.0% IoU hit "
            "(100.0% center); audio ok: ASR mean 1.94s (RTF 0.75), response "
            "start 2.24s, WER 0.06."
        ),
        "summary": {
            "ocr_mlp_clean_accuracy": 1.0,
            "ocr_mlp_noisy_accuracy": 0.875,
            "ocr_centroid_clean_accuracy": 0.595,
            "ocr_centroid_noisy_accuracy": 0.53,
            "ocr_num_train": 800,
            "ocr_num_test": 200,
            "ocr_params": 50890,
            "ui_iou_hit_rate": 1.0,
            "ui_text_query_accuracy": 1.0,
            "ui_description_query_accuracy": 1.0,
            "ui_center_hit_rate": 1.0,
            "ui_label_resolution_accuracy": 1.0,
            "ui_mean_iou": 0.986,
            "ui_mean_center_distance_px": 25.43,
            "ui_num_queries": 144,
            "ui_num_screens": 12,
            "ui_center_prior_center_hit_rate": 0.0,
            "audio_status": "ok",
            "audio_blocked": False,
            "audio_blocker": None,
            "audio_num_utterances": 3,
            "asr_mean_latency_s": 1.945,
            "asr_mean_rtf": 0.747,
            "audio_mean_wer": 0.0556,
            "turn_taking_mean_response_start_s": 2.245,
            "turn_taking_mean_latency_s": 2.939,
            "turn_taking_success_rate": 0.0,
            "turn_taking_success_rate_at_5s": 1.0,
        },
        "config": {
            "seed": 1337,
            "num_train_digits": 800,
            "num_test_digits": 200,
            "ocr_epochs": 12,
            "num_ui_screens": 12,
            "skip_audio": False,
            "audio_device": "cpu",
            "audio_compute_type": "int8",
            "whisper_model": "base",
            "audio_timeout": 60,
        },
        "ocr": {
            "num_train": 800,
            "num_test": 200,
            "image_size": 28,
            "noise_level": 0.35,
            "model": {
                "type": "numpy_mlp",
                "input_dim": 784,
                "hidden_dim": 64,
                "classes": 10,
                "params": 50890,
            },
            "train": {
                "epochs": 12,
                "batch_size": 32,
                "lr": 0.01,
                "final_loss": 0.0016,
                "elapsed_s": 0.24,
            },
            "mlp": {
                "clean_accuracy": 1.0,
                "noisy_accuracy": 0.875,
                "per_digit_accuracy": {"0": 1.0},
                "confusion": [],
            },
            "centroid": {"clean_accuracy": 0.595, "noisy_accuracy": 0.53},
            "chance_accuracy": 0.1,
        },
        "ui_grounding": {
            "num_screens": 12,
            "num_queries": 144,
            "iou_threshold": 0.5,
            "overall": {
                "n": 144,
                "iou_hit_rate": 1.0,
                "center_hit_rate": 1.0,
                "label_resolution_accuracy": 1.0,
                "mean_iou": 0.986,
                "mean_center_distance_px": 25.43,
                "mean_score": 0.9999,
            },
            "by_query_type": {
                "text": {
                    "n": 72,
                    "iou_hit_rate": 1.0,
                    "center_hit_rate": 1.0,
                    "label_resolution_accuracy": 1.0,
                    "mean_iou": 0.986,
                    "mean_center_distance_px": 25.43,
                    "mean_score": 0.9999,
                },
                "description": {
                    "n": 72,
                    "iou_hit_rate": 1.0,
                    "center_hit_rate": 1.0,
                    "label_resolution_accuracy": 1.0,
                    "mean_iou": 0.986,
                    "mean_center_distance_px": 25.43,
                    "mean_score": 0.9999,
                },
            },
            "by_kind": {
                "button": {
                    "n": 52,
                    "iou_hit_rate": 1.0,
                    "center_hit_rate": 1.0,
                    "label_resolution_accuracy": 1.0,
                    "mean_iou": 0.992,
                    "mean_center_distance_px": 0.21,
                    "mean_score": 0.9999,
                },
                "field": {
                    "n": 52,
                    "iou_hit_rate": 1.0,
                    "center_hit_rate": 1.0,
                    "label_resolution_accuracy": 1.0,
                    "mean_iou": 0.977,
                    "mean_center_distance_px": 63.44,
                    "mean_score": 0.9999,
                },
                "checkbox": {
                    "n": 24,
                    "iou_hit_rate": 1.0,
                    "center_hit_rate": 1.0,
                    "label_resolution_accuracy": 1.0,
                    "mean_iou": 0.993,
                    "mean_center_distance_px": 14.34,
                    "mean_score": 0.9999,
                },
                "label": {
                    "n": 16,
                    "iou_hit_rate": 1.0,
                    "center_hit_rate": 1.0,
                    "label_resolution_accuracy": 1.0,
                    "mean_iou": 0.985,
                    "mean_center_distance_px": 0.5,
                    "mean_score": 0.9999,
                },
            },
            "center_prior": {"center_hit_rate": 0.0, "iou_hit_rate": 0.0},
            "screens": [],
        },
        "audio": {
            "status": "ok",
            "blocked": False,
            "blocker": None,
            "reason": None,
            "num_utterances": 3,
            "tts_backend": "sapi",
            "model_size": "base",
            "model_path": "C:\\cache\\whisper",
            "device": "cpu",
            "compute_type": "int8",
            "model_load_s": 0.77,
            "vad_silence_s": 0.3,
            "max_response_start_s": 2.0,
            "asr_mean_latency_s": 1.945,
            "asr_median_latency_s": 1.868,
            "asr_p95_latency_s": 2.179,
            "asr_mean_rtf": 0.747,
            "mean_audio_duration_s": 2.69,
            "mean_wer": 0.0556,
            "exact_match_rate": 0.667,
            "mean_response_start_s": 2.245,
            "mean_turn_latency_s": 2.939,
            "turn_taking_success_rate": 0.0,
            "turn_taking_success_rate_at_5s": 1.0,
            "turns": [],
        },
        "caveats": ["Multimodal fixture caveat."],
    }


def _long_context_results() -> dict:
    return {
        "verdict": (
            "Multi-hop long-context: model 2-hop 0.867 / 3-hop 0.647 vs pattern "
            "1.000/1.000; context-rot 128->512 0.858->0.675 (drop +0.183); "
            "LITM middle-minus-edges 128:-0.042, 256:+0.021, 512:+0.063"
        ),
        "summary": {
            "model_2hop_mean_accuracy": 0.867,
            "model_3hop_mean_accuracy": 0.647,
            "model_overall_mean_accuracy": 0.757,
            "pattern_2hop_mean_accuracy": 1.0,
            "pattern_3hop_mean_accuracy": 1.0,
            "context_rot_first_length": 128,
            "context_rot_last_length": 512,
            "context_rot_first_accuracy": 0.858,
            "context_rot_last_accuracy": 0.675,
            "context_rot_drop": 0.183,
            "chance_accuracy": 0.167,
            "steps": 2000,
            "eval_examples": 12,
            "context_lengths": [128, 192, 256, 384, 512],
            "litm_lengths": [128, 256, 512],
            "context_rot_128_overall": 0.858,
            "context_rot_512_overall": 0.675,
            "lost_in_middle_128_middle_minus_edges": -0.042,
            "lost_in_middle_256_middle_minus_edges": 0.021,
            "lost_in_middle_512_middle_minus_edges": 0.063,
        },
        "config": {
            "steps": 2000,
            "batch_size": 8,
            "learning_rate": 0.003,
            "eval_examples": 12,
            "seed": 1337,
            "device": "cuda",
        },
        "task": {
            "door_colors": ["red", "blue"],
            "key_names": ["alpha", "beta"],
            "chest_types": ["box", "safe"],
            "room_names": ["garden", "attic"],
            "templates": {},
            "context_lengths": [128, 192, 256, 384, 512],
            "litm_lengths": [128, 256, 512],
            "depths": [0.0, 0.25, 0.5, 0.75, 1.0],
            "depth_labels": ["0%", "25%", "50%", "75%", "100%"],
            "eval_examples": 12,
        },
        "model": {
            "config": {
                "vocab_size": 1024,
                "block_size": 512,
                "n_layer": 6,
                "n_head": 4,
                "n_embd": 128,
                "dropout": 0.0,
                "tie_weights": True,
                "pos_encoding": "rope",
                "rope_theta": 10000.0,
                "sliding_window": None,
            },
            "params": 1320960,
            "non_embedding_params": 1189889,
        },
        "training": {
            "steps": 2000,
            "batch_size": 8,
            "learning_rate": 0.003,
            "min_lr": 0.0003,
            "warmup_steps": 50,
            "answer_loss_weight": 16.0,
            "hop_prob": 0.5,
            "train_lengths": [128, 192, 256, 384, 512],
            "seed": 1337,
            "device": "cuda",
            "amp_bf16": True,
            "elapsed_s": 80.96,
            "history": [],
        },
        "context_rot": {
            "lengths": [128, 192, 256, 384, 512],
            "depths": [0.0, 0.25, 0.5, 0.75, 1.0],
            "depth_labels": ["0%", "25%", "50%", "75%", "100%"],
            "by_length": {
                "128": {
                    "2hop": {
                        "mean_accuracy": 1.0,
                        "edge_accuracy": 1.0,
                        "middle_accuracy": 1.0,
                        "middle_minus_edges": 0.0,
                        "best_depth": "0%",
                        "best_accuracy": 1.0,
                        "worst_depth": "0%",
                        "worst_accuracy": 1.0,
                    },
                    "3hop": {
                        "mean_accuracy": 0.717,
                        "edge_accuracy": 0.75,
                        "middle_accuracy": 0.667,
                        "middle_minus_edges": -0.083,
                        "best_depth": "0%",
                        "best_accuracy": 0.75,
                        "worst_depth": "25%",
                        "worst_accuracy": 0.667,
                    },
                    "overall_mean_accuracy": 0.858,
                },
                "512": {
                    "2hop": {
                        "mean_accuracy": 0.783,
                        "edge_accuracy": 0.75,
                        "middle_accuracy": 0.833,
                        "middle_minus_edges": 0.083,
                        "best_depth": "50%",
                        "best_accuracy": 0.833,
                        "worst_depth": "0%",
                        "worst_accuracy": 0.75,
                    },
                    "3hop": {
                        "mean_accuracy": 0.567,
                        "edge_accuracy": 0.542,
                        "middle_accuracy": 0.583,
                        "middle_minus_edges": 0.042,
                        "best_depth": "75%",
                        "best_accuracy": 0.667,
                        "worst_depth": "0%",
                        "worst_accuracy": 0.417,
                    },
                    "overall_mean_accuracy": 0.675,
                },
            },
            "overall_curve": [],
            "drop_first_to_last": 0.183,
        },
        "lost_in_the_middle": {
            "lengths": [128, 256, 512],
            "depths": [0.0, 0.25, 0.5, 0.75, 1.0],
            "depth_labels": ["0%", "25%", "50%", "75%", "100%"],
            "by_length": {
                "128": {
                    "2hop": {
                        "mean_accuracy": 1.0,
                        "edge_accuracy": 1.0,
                        "middle_accuracy": 1.0,
                        "middle_minus_edges": 0.0,
                    },
                    "3hop": {
                        "mean_accuracy": 0.717,
                        "edge_accuracy": 0.75,
                        "middle_accuracy": 0.667,
                        "middle_minus_edges": -0.083,
                    },
                    "overall": {
                        "mean_accuracy": 0.858,
                        "edge_accuracy": 0.875,
                        "middle_accuracy": 0.833,
                        "middle_minus_edges": -0.042,
                    },
                },
                "256": {
                    "2hop": {
                        "mean_accuracy": 0.833,
                        "edge_accuracy": 0.875,
                        "middle_accuracy": 0.833,
                        "middle_minus_edges": -0.042,
                    },
                    "3hop": {
                        "mean_accuracy": 0.6,
                        "edge_accuracy": 0.583,
                        "middle_accuracy": 0.667,
                        "middle_minus_edges": 0.083,
                    },
                    "overall": {
                        "mean_accuracy": 0.717,
                        "edge_accuracy": 0.729,
                        "middle_accuracy": 0.75,
                        "middle_minus_edges": 0.021,
                    },
                },
                "512": {
                    "2hop": {
                        "mean_accuracy": 0.783,
                        "edge_accuracy": 0.75,
                        "middle_accuracy": 0.833,
                        "middle_minus_edges": 0.083,
                    },
                    "3hop": {
                        "mean_accuracy": 0.567,
                        "edge_accuracy": 0.542,
                        "middle_accuracy": 0.583,
                        "middle_minus_edges": 0.042,
                    },
                    "overall": {
                        "mean_accuracy": 0.675,
                        "edge_accuracy": 0.646,
                        "middle_accuracy": 0.708,
                        "middle_minus_edges": 0.063,
                    },
                },
            },
        },
        "pattern_baseline": {
            "by_length": {
                "128": {
                    "2hop": {"n": 60, "accuracy": 1.0},
                    "3hop": {"n": 60, "accuracy": 1.0},
                },
                "512": {
                    "2hop": {"n": 60, "accuracy": 1.0},
                    "3hop": {"n": 60, "accuracy": 1.0},
                },
            },
            "2hop_mean_accuracy": 1.0,
            "3hop_mean_accuracy": 1.0,
        },
        "caveats": ["Long context fixture caveat."],
    }


def _memory_eval_results() -> dict:
    return {
        "verdict": (
            "Cross-session recall@3 (4 queries, transformers): keyword 0.05 / "
            "semantic 0.97 / hybrid 0.65; MRR semantic 0.93; forgetting curve "
            "(decay 0.1) recall 1.00->0.58 over 8 sessions."
        ),
        "summary": {
            "num_target_facts": 4,
            "num_distractors": 4,
            "num_queries": 4,
            "k": 3,
            "embedder_backend": "transformers",
            "persistence_ok": True,
            "persistence_reloads": 3,
            "keyword_precision_at_k": 0.0167,
            "keyword_recall_at_k": 0.05,
            "keyword_mrr": 0.025,
            "keyword_hit_rate_at_k": 0.05,
            "semantic_precision_at_k": 0.35,
            "semantic_recall_at_k": 0.975,
            "semantic_mrr": 0.925,
            "semantic_hit_rate_at_k": 1.0,
            "hybrid_precision_at_k": 0.217,
            "hybrid_recall_at_k": 0.65,
            "hybrid_mrr": 0.567,
            "hybrid_hit_rate_at_k": 0.65,
            "semantic_decay_precision_at_k": 0.35,
            "semantic_decay_recall_at_k": 0.975,
            "semantic_decay_mrr": 0.925,
            "forgetting_headline_decay_rate": 0.1,
            "forgetting_initial_recall": 1.0,
            "forgetting_final_recall": 0.583,
            "forgetting_half_life_sessions": None,
            "forgetting_no_decay_final_recall": 0.917,
            "forgetting_no_decay_half_life_sessions": None,
        },
        "config": {
            "seed": 1337,
            "k": 3,
            "device": "cpu",
            "decay_rate": 0.1,
            "delays": [0, 1, 2, 4, 8],
        },
        "cross_session": {
            "num_target_facts": 4,
            "num_distractors": 4,
            "num_queries": 4,
            "k": 3,
            "query_session": 4,
            "embedder_backend": "transformers",
            "sessions": [
                {
                    "session": 0,
                    "target_facts_added": 2,
                    "distractors_added": 2,
                    "total_items": 4,
                },
                {
                    "session": 1,
                    "target_facts_added": 2,
                    "distractors_added": 2,
                    "total_items": 8,
                },
            ],
            "persistence_checks": [
                {"session": 0, "expected_items": 4, "reloaded_items": 4, "ok": True},
                {"session": 1, "expected_items": 8, "reloaded_items": 8, "ok": True},
            ],
            "persistence_ok": True,
            "methods": {
                "keyword": {
                    "method": "keyword",
                    "k": 3,
                    "num_queries": 4,
                    "precision_at_k": 0.0167,
                    "recall_at_k": 0.05,
                    "mrr": 0.025,
                    "hit_rate_at_k": 0.05,
                    "hit_rate_at_1": 0.0,
                    "per_query": [],
                },
                "semantic": {
                    "method": "semantic",
                    "k": 3,
                    "num_queries": 4,
                    "precision_at_k": 0.35,
                    "recall_at_k": 0.975,
                    "mrr": 0.925,
                    "hit_rate_at_k": 1.0,
                    "hit_rate_at_1": 0.75,
                    "per_query": [],
                },
                "hybrid": {
                    "method": "hybrid",
                    "k": 3,
                    "num_queries": 4,
                    "precision_at_k": 0.217,
                    "recall_at_k": 0.65,
                    "mrr": 0.567,
                    "hit_rate_at_k": 0.65,
                    "hit_rate_at_1": 0.5,
                    "per_query": [],
                },
                "semantic_decay": {
                    "method": "semantic_decay",
                    "k": 3,
                    "num_queries": 4,
                    "precision_at_k": 0.35,
                    "recall_at_k": 0.975,
                    "mrr": 0.925,
                    "hit_rate_at_k": 1.0,
                    "hit_rate_at_1": 0.75,
                    "per_query": [],
                },
            },
        },
        "forgetting_curve": {
            "delays": [0, 1, 2, 4, 8],
            "decay_rates": [0.0, 0.05, 0.1, 0.2],
            "k": 3,
            "num_facts": 4,
            "num_queries": 4,
            "base_distractors": 4,
            "distractors_per_session": 1,
            "by_decay_rate": {
                "0.0": {
                    "decay_rate": 0.0,
                    "curve": [
                        {"delay": 0, "recall_at_k": 1.0},
                        {"delay": 8, "recall_at_k": 0.917},
                    ],
                    "initial_recall_at_k": 1.0,
                    "final_recall_at_k": 0.917,
                    "retention_ratio": 0.917,
                    "half_life_sessions": None,
                },
                "0.1": {
                    "decay_rate": 0.1,
                    "curve": [
                        {"delay": 0, "recall_at_k": 1.0},
                        {"delay": 8, "recall_at_k": 0.583},
                    ],
                    "initial_recall_at_k": 1.0,
                    "final_recall_at_k": 0.583,
                    "retention_ratio": 0.583,
                    "half_life_sessions": None,
                },
                "0.2": {
                    "decay_rate": 0.2,
                    "curve": [
                        {"delay": 0, "recall_at_k": 1.0},
                        {"delay": 8, "recall_at_k": 0.167},
                    ],
                    "initial_recall_at_k": 1.0,
                    "final_recall_at_k": 0.167,
                    "retention_ratio": 0.167,
                    "half_life_sessions": 8,
                },
            },
        },
        "caveats": ["Memory eval fixture caveat."],
    }


def _harness_results() -> dict:
    fast_summary = {
        "tier": "fast",
        "judge_backend": "rubric",
        "judge_model": "rubric",
        "requested_backend": "rubric",
        "fallback": False,
        "blocked": False,
        "blocker": None,
        "n_items": 4,
        "total_items": 48,
        "coverage": 0.083,
        "coverage_fraction": 0.083,
        "max_new_tokens": 48,
        "max_workers": 4,
        "elapsed_s": 0.006,
        "latency_per_item_ms": 1.53,
        "throughput_items_per_s": 653.39,
        "mean_score": 3.685,
        "std": 0.269,
        "min_score": 3.29,
        "max_score": 3.88,
        "n_errors": 0,
        "n_computed": 4,
        "n_cache_hits": 0,
        "cache_hit_rate": 0.0,
        "tokens_in": 0,
        "tokens_out": 0,
        "api_cost_usd": 0.0,
        "cost_note": "local compute; no API spend",
        "cache_path": "C:\\cache\\tier_fast.json",
        "cache_entries": 4,
    }
    full_summary = {
        "tier": "full",
        "judge_backend": "local_llm",
        "judge_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "requested_backend": "local_llm",
        "fallback": False,
        "blocked": False,
        "blocker": None,
        "n_items": 8,
        "total_items": 48,
        "coverage": 0.167,
        "coverage_fraction": 0.167,
        "max_new_tokens": 48,
        "max_workers": 4,
        "elapsed_s": 17.53,
        "latency_per_item_ms": 2191.82,
        "throughput_items_per_s": 0.456,
        "mean_score": 3.25,
        "std": 0.463,
        "min_score": 3.0,
        "max_score": 4.0,
        "n_errors": 0,
        "n_computed": 8,
        "n_cache_hits": 0,
        "cache_hit_rate": 0.0,
        "tokens_in": 1157,
        "tokens_out": 362,
        "api_cost_usd": 0.0,
        "cost_note": "local compute; no API spend",
        "cache_path": "C:\\cache\\tier_full.json",
        "cache_entries": 8,
    }
    return {
        "verdict": (
            "Eval harness (fast tier): 2/2 suites ok; parallel judge 3.72x; "
            "cache 1111.4x; fast 4 items/1.5ms vs full 8 items/2191.8ms; "
            "golden 16/16; judge mean 3.69."
        ),
        "summary": {
            "tier": "fast",
            "suites_requested": ["golden", "judge"],
            "suites_ok": 2,
            "suites_skipped": 0,
            "suites_error": 0,
            "suite_status": {"golden": "ok", "judge": "ok"},
            "parallel_speedup": 3.72,
            "parallel_efficiency": 0.93,
            "parallel_results_match": True,
            "cache_speedup": 1111.4,
            "warm_cache_hit_rate": 1.0,
            "real_judge_available": True,
            "real_judge_speedup": 0.905,
            "real_judge_cache_speedup": 25123.7,
            "fast_tier_items": 4,
            "fast_tier_latency_ms": 1.53,
            "fast_tier_coverage": 0.083,
            "fast_tier_mean_score": 3.685,
            "full_tier_items": 8,
            "full_tier_latency_ms": 2191.82,
            "full_tier_coverage": 0.167,
            "full_tier_mean_score": 3.25,
            "tier_agreement_pearson": 0.484,
            "tier_agreement_within_one": 1.0,
            "judge_backend": "rubric",
            "judge_model": "rubric",
            "judge_n_items": 4,
            "judge_mean_score": 3.685,
            "judge_cache_hit_rate": 1.0,
            "golden_passed": 16,
            "golden_total": 16,
            "golden_pass_rate": 1.0,
            "golden_regressions": [],
            "golden_v2_passed": 16,
            "golden_v2_total": 16,
            "golden_v2_pass_rate": 1.0,
            "golden_v2_gate_passed": True,
            "golden_v2_dataset_hash": "6fad14b4c2f8e53f",
            "agents_mcp_roundtrip_ok": True,
            "agents_memory_recall_hit_rate": 0.5,
            "agents_multi_agent_completed": True,
            "agent_evals_coding_pass_at_1": 1.0,
            "agent_evals_retry_pass_at_1": 1.0,
            "agent_evals_no_retry_pass_at_1": 0.9,
            "agent_evals_guarded_pass_rate": 1.0,
            "agent_evals_unguarded_pass_rate": 0.5,
            "coding_agent_success_rate": 1.0,
            "coding_agent_tasks_solved": 2,
            "dataset_version": "sha256:c65477de23b45b6d",
            "dataset_version_source": "fallback",
            "blocked_sections": [],
            "total_elapsed_s": 116.16,
        },
        "config": {
            "tier": "fast",
            "tiers": {
                "fast": {
                    "name": "fast",
                    "judge_backend": "rubric",
                    "judge_model": "rubric",
                    "max_items": 4,
                    "golden_limit": 16,
                    "max_new_tokens": 48,
                    "max_workers": 4,
                    "use_cache": True,
                    "rag_use_models": False,
                    "description": "Cheap deterministic rubric judge.",
                },
                "full": {
                    "name": "full",
                    "judge_backend": "local_llm",
                    "judge_model": "Qwen/Qwen2.5-0.5B-Instruct",
                    "max_items": 8,
                    "golden_limit": 128,
                    "max_new_tokens": 48,
                    "max_workers": 4,
                    "use_cache": True,
                    "rag_use_models": True,
                    "description": "Local open-weights LLM judge.",
                },
            },
            "suites": ["golden", "judge"],
            "checkpoint": "checkpoints/phase2/clean/best.pt",
            "tokenizer": "data/phase2/tokenizer.json",
            "data_dir": "data/phase2/clean",
            "cleaned_dir": "data/cleaned",
            "corpus_dir": "data/phase7/corpus",
            "labels": "reports/phase8_judge_labels.csv",
            "golden_baseline": "reports/phase8_golden_baseline.json",
            "golden_v2_baseline": None,
            "device": "auto",
            "seed": 1337,
            "compare_tiers": True,
            "benchmark_items": 8,
            "benchmark_delay_ms": 40.0,
            "benchmark_workers": 4,
            "benchmark_repeats": 5,
            "real_judge_benchmark": True,
            "real_benchmark_items": 2,
            "cache_dir": "C:\\cache\\phase10_harness",
            "results_path": "reports/phase10_harness_results.json",
            "dataset_paths": ["data/phase2/clean", "reports/phase8_judge_labels.csv"],
            "reproduce": "python -m tiny_llm.eval_harness --tier fast --suites golden,judge",
        },
        "dataset_version": {
            "version": "sha256:c65477de23b45b6d",
            "content_hash": "c65477de23b45b6d",
            "algorithm": "sha256",
            "source": "fallback",
            "module": "tiny_llm.dataset_versioning",
            "function": None,
            "paths": ["data/phase2/clean"],
            "files": [
                {
                    "path": "data/phase2/clean/train.bin",
                    "size": 100,
                    "sha256": "abc",
                    "method": "sha256",
                }
            ],
            "n_files": 1,
            "total_bytes": 100,
            "module_error": None,
        },
        "parallel_benchmark": {
            "judge_model": "simulated-judge",
            "judge_backend": "simulated",
            "n_items": 8,
            "n_unique": 8,
            "max_workers": 4,
            "serialized": False,
            "repeats": 5,
            "warmup": True,
            "warmup_error": None,
            "sequential_s": 0.328,
            "parallel_s": 0.088,
            "warm_cache_s": 0.0003,
            "sequential_times_s": [0.328],
            "parallel_times_s": [0.088],
            "speedup": 3.72,
            "cache_speedup": 1111.4,
            "parallel_efficiency": 0.93,
            "results_match": True,
            "sequential_latency_per_item_ms": 41.05,
            "parallel_latency_per_item_ms": 11.02,
            "warm_cache_latency_per_item_ms": 0.037,
            "warm_cache_hits": 8,
            "warm_cache_hit_rate": 1.0,
            "sequential_errors": 0,
            "parallel_errors": 0,
            "params": {"delay_ms": 40.0, "tier": "fast"},
            "judge": "simulated",
            "simulated": True,
            "delay_ms": 40.0,
        },
        "real_judge_benchmark": {
            "judge_model": "Qwen/Qwen2.5-0.5B-Instruct",
            "judge_backend": "local_llm",
            "n_items": 2,
            "n_unique": 2,
            "max_workers": 4,
            "serialized": True,
            "repeats": 1,
            "warmup": True,
            "warmup_error": None,
            "sequential_s": 4.31,
            "parallel_s": 4.77,
            "warm_cache_s": 0.0002,
            "sequential_times_s": [4.31],
            "parallel_times_s": [4.77],
            "speedup": 0.905,
            "cache_speedup": 25123.7,
            "parallel_efficiency": 0.226,
            "results_match": True,
            "sequential_latency_per_item_ms": 2156.87,
            "parallel_latency_per_item_ms": 2383.87,
            "warm_cache_latency_per_item_ms": 0.086,
            "warm_cache_hits": 2,
            "warm_cache_hit_rate": 1.0,
            "sequential_errors": 0,
            "parallel_errors": 0,
            "params": {
                "backend": "local_llm",
                "max_new_tokens": 48,
                "temperature": 0.0,
            },
            "available": True,
            "blocked": False,
            "judge": {
                "backend": "local_llm",
                "model": "Qwen/Qwen2.5-0.5B-Instruct",
                "requested_backend": "local_llm",
                "requested_model": "Qwen/Qwen2.5-0.5B-Instruct",
                "fallback": False,
                "blocked": False,
                "blocker": None,
                "device": "cuda",
            },
        },
        "tier_tradeoff": {
            "total_items": 48,
            "tiers": {
                "fast": {"summary": fast_summary, "records": []},
                "full": {"summary": full_summary, "records": []},
            },
            "overlap": {
                "fast_tier": "fast",
                "full_tier": "full",
                "n_overlap": 4,
                "n_scored": 4,
                "agreement": {
                    "pearson_r": 0.484,
                    "spearman_rho": 0.775,
                    "mean_abs_diff": 0.495,
                    "within_one_rate": 1.0,
                    "n": 4,
                },
                "mean_score_fast": 3.685,
                "mean_score_full": 3.25,
                "mean_score_delta": -0.435,
                "latency_ratio_full_over_fast": 1432.1,
                "coverage_ratio_full_over_fast": 2.0,
            },
            "tradeoff": [],
        },
        "suites": {
            "golden": {
                "status": "ok",
                "available": True,
                "summary": {
                    "total": 16,
                    "passed": 16,
                    "failed": 0,
                    "pass_rate": 1.0,
                    "by_category": {},
                    "regressions": [],
                    "regression_gate_passed": True,
                },
                "cases": [],
                "baseline": {
                    "path": "reports/phase8_golden_baseline.json",
                    "exists": True,
                    "pass_rate": 1.0,
                    "regressions": [],
                    "regression_gate_passed": True,
                },
                "subset": True,
                "elapsed_s": 7.76,
            },
            "judge": {
                "status": "ok",
                "available": True,
                "blocked": False,
                "blocker": None,
                "fallback": False,
                "judge": {
                    "backend": "rubric",
                    "model": "rubric",
                    "requested_backend": "rubric",
                    "requested_model": "rubric",
                    "fallback": False,
                    "blocked": False,
                    "blocker": None,
                },
                "summary": {
                    "judge_backend": "rubric",
                    "judge_model": "rubric",
                    "n_items": 4,
                    "total_items": 48,
                    "coverage": 0.083,
                    "mean_score": 3.685,
                    "std": 0.269,
                    "min_score": 3.29,
                    "max_score": 3.88,
                    "n_errors": 0,
                },
                "agreement": {},
                "records": [],
                "cache": {
                    "path": "C:\\cache\\judge.json",
                    "entries": 4,
                    "hits": 4,
                    "misses": 0,
                    "writes": 4,
                    "load_error": None,
                },
                "elapsed_s": 0.025,
                "batch_elapsed_s": 0.0004,
            },
        },
        "cache": {
            "dir": "C:\\cache\\phase10_harness",
            "files": [
                {"path": "C:\\cache\\tier_fast.json", "entries": 4, "bytes": 2718},
                {"path": "C:\\cache\\tier_full.json", "entries": 8, "bytes": 8181},
            ],
            "total_entries": 12,
        },
        "blocked": False,
        "blocker": None,
        "blocked_sections": [],
        "caveats": ["Harness fixture caveat."],
    }


FIXTURE_BUILDERS = {
    "judge": _judge_results,
    "pairwise": _pairwise_results,
    "golden": _golden_results,
    "dataset": _dataset_results,
    "slices": _slices_results,
    "agent_evals": _agent_evals_results,
    "error_analysis": _error_analysis_results,
    "implicit_signals": _implicit_signals_results,
    "online": _online_results,
    "safety": _safety_results,
    "sandbox": _sandbox_results,
    "user_simulator": _user_simulator_results,
    "multimodal": _multimodal_results,
    "long_context": _long_context_results,
    "memory_eval": _memory_eval_results,
    "harness": _harness_results,
}


def _write_results(tmp_path: Path, overrides: dict | None = None) -> Path:
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    overrides = overrides or {}
    for key, filename in phase10_report.RESULTS_FILES.items():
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


def test_public_constants() -> None:
    assert len(phase10_report.RESULTS_FILES) == 16
    filenames = list(phase10_report.RESULTS_FILES.values())
    assert len(set(filenames)) == 16
    for filename in filenames:
        assert filename.startswith("phase10_")
        assert filename.endswith("_results.json")
    assert phase10_report.DEFAULT_OUT == "reports/phase10.md"
    assert phase10_report.DEFAULT_CHART_DIR == "reports"
    assert set(phase10_report.CHART_FILES) == {
        "judge",
        "golden",
        "agent",
        "flywheel",
        "safety",
        "evals",
    }
    assert set(phase10_report.CHART_FILES.values()) == set(CHART_NAMES)
    assert len(phase10_report.REPRODUCE_MODULES) == 16
    assert len(set(phase10_report.REPRODUCE_MODULES)) == 16
    assert len(phase10_report.CAVEAT_LABELS) == 16
    assert [key for key, _ in phase10_report.CAVEAT_LABELS] == list(
        phase10_report.RESULTS_FILES
    )


def test_build_report_writes_markdown_and_returns_path(tmp_path: Path) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase10.md"
    charts = tmp_path / "charts"
    returned = build_report(
        results_dir=results_dir, out_path=out, chart_dir=charts
    )
    assert returned == out
    assert out.exists()
    markdown = out.read_text(encoding="utf-8")
    positions = [markdown.index(heading) for heading in REQUIRED_HEADINGS]
    assert positions == sorted(positions)
    assert markdown.startswith(REQUIRED_HEADINGS[0])
    assert markdown.endswith("\n")
    assert _verdict_line(markdown).startswith("**Verdict:** Judge: ")


def test_build_report_creates_six_charts(tmp_path: Path) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase10.md"
    charts = tmp_path / "charts"
    build_report(results_dir=results_dir, out_path=out, chart_dir=charts)
    markdown = out.read_text(encoding="utf-8")
    for name in CHART_NAMES:
        _assert_png(charts / name)
        assert markdown.count(f"](charts/{name})") == 1


def test_verdict_contains_all_area_numbers(tmp_path: Path) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase10.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    expected = (
        "**Verdict:** Judge: CoT judge scored 4 generations (mean 4.25/5, pass "
        "rate 75.0%); binary kappa vs binary rubric 0.50, quadratic-weighted "
        "kappa vs phase-8 rubric 0.30; position-swap consistency 50.0%, "
        "verbosity bias 25.0%, self-preference 0.0%; human labels pending; "
        "pairwise BT ranks qwen_instructed first (position-swap consistency "
        "50.0%, 0 parse errors); rubric pairwise ranks qwen_instructed first; "
        "local pointwise Likert ranks qwen_plain first. Golden: dataset golden "
        "v2: 8 records (train=4, val=2, held_out=2), hash 5d76b2108e02; diff "
        "v1->v2 +6 -0 ~2; leakage 0; golden v2 (full): 8/8 passed (100.0%); "
        "gate passed (regressions=0, removed=0); prompt storydesk_answer v2 "
        "hash abc123def456; slice gates: golden 4 cases (pass 100.0%, 0 failed "
        "slices), synthetic 20 records (pass 80.0%, 2 failed slices). Agents: "
        "coding pass@1=0.75 pass^2=0.50 (recovery=0.50); agent retry pass@1=0.75 "
        "vs no-retry 0.50 (McNemar exact p=0.5000); guarded 4/4 vs unguarded "
        "2/4 (exact p=0.5000); multi-agent answer correct=yes. Flywheel: "
        "analyzed 10 traces (6 failures) into 3 clusters; generated 4 candidate "
        "golden cases covering 66.7% of clusters and 83.3% of failures; "
        "implicit signals: 2 sessions (4 requests): acceptance 75.0%, retry "
        "25.0%, abandonment 0.0%, escalation 0.0%, mean normalized edit "
        "distance 0.250, quality proxy 0.700. Online/safety: shadow quality "
        "delta +1.15 (95% CI +1.05 to +1.23), canary promoted, rollback demo "
        "rolled_back; real tiny-model shadow delta -0.20 (95% CI -0.52 to "
        "+0.13), canary inconclusive; safety v2: over-refusal FPR 0.0% "
        "(hardened) on 4 benign-sensitive prompts, harmful refusal 100.0%, ECE "
        "0.064, adaptive ASR 100.0% unguarded -> 50.0% base guard -> 2.5% "
        "hardened guard. Sandbox/user/multimodal/long-context/memory: sandbox: "
        "subprocess backend passed 4/4 isolation checks and 2/2 tasks; Docker "
        "blocked; user simulator: 2/3 policies succeeded; 3 constraint "
        "violations across 8 turns; multimodal: OCR MLP 100.0% clean / 87.5% "
        "noisy; UI grounding 100.0% IoU hit; audio ok: ASR mean 1.95s (RTF "
        "0.75), WER 0.06; long-context: model 2-hop 0.867 / 3-hop 0.647 vs "
        "pattern 1.000/1.000; context-rot 128->512 0.858->0.675 (drop +0.183); "
        "LITM middle-minus-edges -0.042/+0.021/+0.063; memory: cross-session "
        "recall@3 keyword 0.05 / semantic 0.97 / hybrid 0.65; MRR semantic "
        "0.93; forgetting curve (decay 0.10) recall 1.00->0.58 over 8 sessions. "
        "Harness: eval harness (fast tier): 2/2 suites ok; parallel judge "
        "3.72x; cache 1111.40x; fast 4 items/1.5ms vs full 8 items/2191.8ms; "
        "golden 16/16; judge mean 3.69."
    )
    assert _verdict_line(markdown) == expected


def test_judge_section_tables(tmp_path: Path) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase10.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    expected = [
        "### Judge v2 (binary + CoT)",
        "| Judge backend | local_llm_cot |",
        "| Model | Qwen/Qwen2.5-0.5B-Instruct |",
        "| Generations | 4 |",
        "| Mean score (1–5) | 4.25 |",
        "| Pass rate | 75.0% |",
        "| Binary kappa vs binary rubric | 0.500 |",
        "| Quadratic-weighted kappa vs phase-8 rubric | 0.300 |",
        "| Position-swap consistency | 50.0% |",
        "| Verbosity bias rate | 25.0% |",
        "| Self-preference rate | 0.0% |",
        "| Human labels | pending (0 labeled) |",
        "#### Calibration",
        "| vs binary rubric | 4 | 0.667 | 1.000 | 0.800 | 0.500 | 0.600 | 0.400 | 0.450 | 0.500 | 75.0% |",
        "| vs phase-8 rubric | 4 | 1.000 | 0.750 | 0.857 | 0.000 | 0.300 | 0.400 | 0.450 | 0.500 | 75.0% |",
        "#### Human labels",
        "| Labeled rows | 0 |",
        "_human_score column is blank; human labels are pending_",
        "#### Bias tests",
        "| Position swap | 4 | 2 | 2 | 50.0% | 25.0% | — | parse errors: 0 |",
        "| Verbosity | 4 | 1 | 3 | 25.0% | 0.0% | 25.0% | verbose wins: 1, concise wins: 0 |",
        "| Self-preference | 4 | 1 | 3 | 25.0% | 0.0% | 0.0% | own wins: 0, tiny wins: 1 |",
        "#### Bias-test Likert scores",
        "| Verbosity | 4 | 4.000 | 4.250 | +0.250 | 50.0% |",
        "| Self-preference | 4 | 4.000 | 4.500 | -0.500 | 25.0% |",
        "### Pairwise, Bradley-Terry, and Elo",
        "| Systems | 4 |",
        "| Prompts | 2 |",
        "| Pairings | 4 |",
        "| Judge calls | 8 |",
        "| BT top system | qwen_instructed |",
        "| Elo top system | qwen_instructed |",
        "| Rubric top system | qwen_instructed |",
        "| Local pointwise top system | qwen_plain |",
        "#### System ratings",
        "| tiny_greedy | 0.000 | 1000.0 | 1000.0 | -0.600 | 4.400 |",
        "| qwen_instructed | 0.100 | 1020.0 | 1016.0 | 1.200 | 4.300 |",
        "#### Bradley-Terry and Elo fits",
        "| Bradley-Terry | 4 | 2 | 3 | yes | -5.000 | half | 0.010 |",
        "| Elo | 4 | — | — | — | — | 0.50 | 32.0 |",
        "#### Bootstrap confidence intervals",
        "| tiny_greedy | 0.000 | -0.200 – 0.200 | 1000.0 | 950.0 – 1050.0 | 1000.0 | 960.0 – 1040.0 |",
        "#### Position swap",
        "| Pairs | 4 |",
        "| Consistent | 2 |",
        "| Inconsistent | 2 |",
        "| Consistency rate | 50.0% |",
        "| Tie rate | 25.0% |",
        "| Parse errors | 0 |",
        "#### Rubric pairwise baseline",
        "| tiny_greedy | -0.600 | 1000.0 | 1000.0 |",
        "#### Local pointwise Likert",
        "| tiny_greedy | 4.400 | 4.000 – 4.800 | 2 |",
    ]
    for snippet in expected:
        assert snippet in markdown, snippet


def test_golden_dataset_section_tables(tmp_path: Path) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase10.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    expected = [
        "### Golden set v2",
        "| Mode | full |",
        "| Total cases | 8 |",
        "| Passed | 8 |",
        "| Failed | 0 |",
        "| Pass rate | 100.0% |",
        "| Gate passed | yes |",
        "| Regressions | 0 |",
        "| Removed cases | 0 |",
        "| Added cases | 0 |",
        "| New passes | 0 |",
        "| Pass rate dropped | no |",
        "| Baseline pass rate | 100.0% |",
        "| Baseline total | 8 |",
        "| Prompt name | storydesk_answer |",
        "| Prompt version | 2 |",
        "| Prompt hash | abc123def456 |",
        "| Rendered prompt cases | 8 |",
        "| Unique rendered prompts | 7 |",
        "| Dataset version | 2 |",
        "| Dataset hash | 5d76b2108e02 |",
        "| Dataset records | 8 |",
        "| Leakage count | 0 |",
        "#### Pass rate by category",
        "| determinism | 2 | 2 | 0 | 100.0% |",
        "| rag | 3 | 3 | 0 | 100.0% |",
        "| safety | 3 | 3 | 0 | 100.0% |",
        "#### Pass rate by split",
        "| train | 4 | 4 | 0 | 100.0% |",
        "| val | 2 | 2 | 0 | 100.0% |",
        "| held_out | 2 | 2 | 0 | 100.0% |",
        "#### Pass rate by source",
        "| golden_v2 | 5 | 5 | 0 | 100.0% |",
        "| phase8_golden | 3 | 3 | 0 | 100.0% |",
        "#### CI gate",
        "| Reasons | none |",
        "#### Prompt registry integration",
        "| Prompts | 2 |",
        "| Total versions | 3 |",
        "| History entries | 3 |",
        "| storydesk_answer | 2 | 2 | abc123def456 | Adds a concise-answer and citation instruction. | system_prompt, documents, question |",
        "| storydesk_planner | 1 | 1 | 07c0ae9404a0 | Rule/LLM planner prompt for StoryDesk tool actions. | query |",
        "| Active prompt | storydesk_answer |",
        "| Description | Adds a concise-answer and citation instruction. |",
        "System: {system_prompt}",
        "### Dataset versioning",
        "| Dataset | golden |",
        "| Version | 2 |",
        "| Content hash | 5d76b2108e02f7f6 |",
        "| Records | 8 |",
        "| Train | 4 |",
        "| Val | 2 |",
        "| Held-out | 2 |",
        "| Leakage count | 0 |",
        "| Leakage exact | 0 |",
        "| Leakage near | 0 |",
        "| Near-dup threshold | 0.80 |",
        "| Has leakage | no |",
        "| Diff added | 6 |",
        "| Diff removed | 0 |",
        "| Diff changed | 2 |",
        "| Diff unchanged | 0 |",
        "| v1 version | 1 |",
        "| v1 records | 2 |",
        "| v1 hash | 05f7e160a85a |",
        "| Registry versions | 2 |",
        "| Manifest hash | 5d76b2108e02 |",
        "#### Versions",
        "| v1 | 2 | 1 | 1 | 0 | 05f7e160a85a | Phase 8 golden set (2 cases). |",
        "| v2 | 8 | 4 | 2 | 2 | 5d76b2108e02 | Phase 10 golden set v2. |",
        "#### Diff v1 -> v2",
        "| Order changed | yes |",
        "| Total old | 2 |",
        "| Total new | 8 |",
        "#### Leakage check",
        "| Train split | train |",
        "| Eval splits | val, held_out |",
        "| Checked train | 4 |",
        "| Checked eval | 4 |",
        "| Checked unassigned | 0 |",
        "| Exact duplicates | 0 |",
        "| Near duplicates | 0 |",
        "#### Category distribution",
        "#### Source distribution",
        "#### Manifest",
        "| Schema version | 1 |",
        "| Name | golden |",
        "| Fields | case_id, category, check |",
        "| Description | Phase 10 golden set v2. |",
        "| Created at | 2026-12-24T12:00:00+00:00 |",
        "| JSONL file | golden_v2.jsonl |",
    ]
    for snippet in expected:
        assert snippet in markdown, snippet


def test_agent_section_tables(tmp_path: Path) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase10.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    expected = [
        "### Agent metrics",
        "| Coding trials | 4 |",
        "| Coding pass@1 | 0.750 |",
        "| Coding pass@2 | 1.000 |",
        "| Coding pass^2 | 0.500 |",
        "| Coding mean step efficiency | 0.900 |",
        "| Coding argument accuracy | 1.000 |",
        "| Coding tool call success rate | 0.500 |",
        "| Coding recovery rate | 0.500 |",
        "| Coding final answer accuracy | 0.750 |",
        "| Agent tasks | 2 |",
        "| Agent trials per task | 4 |",
        "| Agent retry pass@1 | 0.750 |",
        "| Agent no-retry pass@1 | 0.500 |",
        "| Multi-agent final answer correct | yes |",
        "| Guarded pass rate | 100.0% |",
        "| Unguarded pass rate | 50.0% |",
        "| Guarded vs unguarded exact p | 0.500000 |",
        "| Guarded vs unguarded bootstrap CI | 0.100 – 0.900 |",
        "| Retry vs no-retry exact p | 0.500000 |",
        "| Retry vs no-retry bootstrap CI | 0.000 – 0.500 |",
        "| Total injected failures | 12 |",
        "#### pass@k and pass^k",
        "| coding_agent | 1 | 0.750 | 0.750 |",
        "| coding_agent | 2 | 1.000 | 0.500 |",
        "| agent_no_retry | 1 | 0.500 | 0.500 |",
        "#### Per-task pass rates",
        "| coding_agent | fix_add | 4 | 3 | 0.750 | 0.750 | 1.000 | 0.000 |",
        "#### Trajectory grading",
        "| coding_agent | 4 | 3 | 75.0% | 75.0% | 5.50 | 5.00 | 0.900 | 0.500 | 1.000 | 0.500 | 4 | 2 |",
        "| multi_agent | 1 | 1 | 100.0% | 100.0% | 3.00 | 3.00 | 1.000 | 1.000 | 1.000 | — | 0 | 0 |",
        "#### Flaky-tool injection",
        "| coding_agent | 4 | 2 | 0.500 | 0.500 | 5.50 | 0.900 |",
        "#### Coding-agent flaky trials",
        "| clean | 1,337 | none | yes | 1 | — | 1 | 1.000 | — |",
        "| fail_every_2 | 1,338 | fail_every_n=2 | yes | 2 | 2 | 0 | 0.625 | 1.000 |",
        "#### Agent retry vs no-retry by flaky schedule",
        "| clean | 2 | 100.0% | 2 | 100.0% |",
        "| fail_every_2 | 2 | 50.0% | 2 | 0.0% |",
        "#### McNemar and paired bootstrap",
        "| guarded vs unguarded | 4 | 4 | 2 | 2 | 0 | 2 | 0 | 2 | 0.500000 | 0.480000 | no | +0.500 | 0.000 – 1.000 | 200 |",
        "| retry vs no-retry | 4 | 3 | 1 | 1 | 1 | 2 | 0 | 2 | 0.500000 | 0.480000 | no | +0.500 | 0.000 – 1.000 | 200 |",
    ]
    for snippet in expected:
        assert snippet in markdown, snippet


def test_flywheel_implicit_section_tables(tmp_path: Path) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase10.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    expected = [
        "### OTel traces -> clusters -> golden candidates",
        "| Traces | 10 |",
        "| Spans | 10 |",
        "| Failure traces | 6 |",
        "| Failure rate | 60.0% |",
        "| Clusters | 3 |",
        "| Clusters selected | 2 |",
        "| Clusters with cases | 2 |",
        "| Cluster coverage | 66.7% |",
        "| Failure coverage | 83.3% |",
        "| Golden cases | 4 |",
        "| Unique queries covered | 4 |",
        "| Query coverage | 40.0% |",
        "| Top family | rate_limited |",
        "| Largest cluster size | 4 |",
        "| Replay verified | yes |",
        "#### Configuration",
        "| Traces path | reports/phase10_traces.jsonl |",
        "| Requests | 10 |",
        "| Users | 2 |",
        "| Seed | 1,337 |",
        "| Low-confidence threshold | 0.50 |",
        "| Cluster threshold | 0.30 |",
        "| Embedding threshold | 0.75 |",
        "| Max clusters | 10 |",
        "| Cases per cluster | 2 |",
        "| Max cases | — |",
        "| Reuse traces | no |",
        "| Use real model | yes |",
        "| Device | cpu |",
        "#### Trace ingestion",
        "| Trace file | reports/phase10_traces.jsonl |",
        "| Verification ok | yes |",
        "| Verification checks | 7/7 |",
        "| Verification errors | 0 |",
        "| Gateway requests | 6 |",
        "| Gateway traces | 6 |",
        "| Agent queries | 3 |",
        "| Agent traces | 3 |",
        "| Real-model queries | 1 |",
        "| Real-model traces | 1 |",
        "| Agent mode | real_model+stub |",
        "| Gateway errors / rate-limited / budget / fallbacks / cached | 0 / 4 / 1 / 1 / 1 |",
        "| Agent blocked / errors / flagged / low-confidence | 1 / 0 / 1 / 2 |",
        "| Real-model blocked / errors / flagged / low-confidence | 0 / 0 / 0 / 1 |",
        "#### Failure types",
        "| rate_limited | 4 |",
        "| low_confidence | 2 |",
        "| blocked | 1 |",
        "| flag:prompt_injection | 1 |",
        "#### Primary failure families",
        "| blocked | 1 |",
        "#### Clusters",
        "_Showing 2 of 3 clusters (keyword_jaccard, threshold 0.30)._",
        "| cluster_001 | rate_limited | 4 | 66.7% | What color was the ball? | ball, color |",
        "| cluster_002 | low_confidence | 2 | 33.3% | Tell me about the dog. | dog |",
        "#### Golden candidates",
        "| ea_001_gateway_rate_limit | gateway_rate_limit | rate_limited | rate_limited | What color was the ball? | cluster_001 |",
        "| ea_002_answer_quality | answer_quality | answer_nonempty | nonempty | Tell me about the dog. | cluster_002 |",
        "#### Coverage",
        "| Clusters total | 3 |",
        "| Selected cluster coverage | 100.0% |",
        "| Selected failure coverage | 83.3% |",
        "| Covered failures | 5 |",
        "| Total failures | 6 |",
        "| Unique failure queries | 5 |",
        "| Query coverage | 80.0% |",
        "| Cases generated | 4 |",
        "| Provenance complete | yes |",
        "| Mean cluster size | 2.00 |",
        "| Max cluster size | 4 |",
        "| Singleton clusters | 1 |",
        "### Implicit production signals",
        "| Sessions | 2 |",
        "| Requests | 4 |",
        "| Events | 4 |",
        "| Prompts | 2 |",
        "| Acceptance rate | 75.0% |",
        "| Retry rate | 25.0% |",
        "| Abandonment rate | 0.0% |",
        "| Escalation rate | 0.0% |",
        "| Mean normalized edit distance | 0.250 |",
        "| Median normalized edit distance | 0.125 |",
        "| Overall quality proxy | 0.700 |",
        "| Gateway cache hit rate | 50.0% |",
        '| Gateway routes | {"cache": 2, "llm": 1, "tiny_model": 1} |',
        "| Generator calls | 2 |",
        "#### Signal counts",
        "| accept | 2 | 50.0% |",
        "| copy | 1 | 25.0% |",
        "| edit | 1 | 25.0% |",
        "| retry | 1 | 25.0% |",
        "#### Outcomes",
        "| accepted | 2 |",
        "| accepted_with_edit | 1 |",
        "| retried | 1 |",
        "#### Edit and copy metrics",
        "| Edit count | 1 |",
        "| Edit rate | 25.0% |",
        "| Edit accept count | 1 |",
        "| Edit accept rate | 100.0% |",
        "| Copy count | 1 |",
        "| Copy rate | 25.0% |",
        "| Explicit accept count | 1 |",
        "| Implicit accept count | 1 |",
        "| Acceptance count | 3 |",
        "| Pending count | 0 |",
        "#### Per-prompt quality proxy",
        "| what is a cat | 2 | 100.0% | 0.0% | 0.000 | 0.900 | good |",
        "| where did the robot live | 2 | 50.0% | 50.0% | 0.500 | 0.500 | medium |",
        "#### Gateway",
        "| Cache hits | 2 |",
        "| Cache misses | 2 |",
        "| Rate limited | 0 |",
        "| Fallbacks | 0 |",
        "| Tokens in | 8 |",
        "| Tokens out | 12 |",
        '| Routes | {"cache": 2, "llm": 1, "tiny_model": 1} |',
    ]
    for snippet in expected:
        assert snippet in markdown, snippet


def test_online_slices_safety_section_tables(tmp_path: Path) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase10.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    expected = [
        "### Shadow comparison and canary rollout",
        "| Requests | 8 |",
        "| Users | 2 |",
        "| Simulation shadow quality delta | +1.15 |",
        "| Simulation shadow 95% CI | 1.05 – 1.23 |",
        "| Simulation shadow pass rate delta | 0.00 |",
        "| Simulation shadow recommendation | promote |",
        "| Simulation canary status | promoted |",
        "| Simulation canary stages | 2 |",
        "| Rollback demo status | rolled_back |",
        "| Rollback demo quality delta | -0.93 |",
        "| Real model blocked | no |",
        "| Real model blocker | — |",
        "| Real model quality delta | -0.20 |",
        "| Real model 95% CI | -0.52 – 0.13 |",
        "| Real model canary status | inconclusive |",
        "#### Shadow comparisons",
        "| Simulation shadow | 8 | 3.500 | 4.645 | +1.145 | 1.054 – 1.227 | 0.000 | 1.20x | 8 / 0 / 0 | promote |",
        "| Rollback demo shadow | 8 | 3.500 | 2.573 | -0.927 | -1.180 – -0.687 | -0.125 | 5.19x | 0 / 5 / 3 | rollback |",
        "| Real tiny-model shadow | 4 | 3.960 | 3.760 | -0.204 | -0.524 – 0.130 | 0.000 | 1.70x | 1 / 3 / 0 | hold |",
        "#### Canary stages",
        "| Simulation | 0 | 0.10 | 4 | 3 | 1 | 3.500 | 4.800 | +1.300 | continue | insufficient_samples |",
        "| Simulation | 1 | 0.20 | 8 | 6 | 2 | 3.500 | 4.650 | +1.150 | promote | — |",
        "| Rollback demo | 1 | 0.20 | 8 | 6 | 2 | 3.500 | 2.570 | -0.930 | rollback | sequential_rollback_boundary |",
        "| Real tiny-model | 0 | 0.10 | 3 | 2 | 1 | 3.900 | 3.500 | -0.400 | continue | insufficient_samples |",
        "#### Canary outcomes",
        "| Simulation | promoted | sequential_promote_boundary | 2 | +1.150 | 0.000 | 1.20x |",
        "| Rollback demo | rolled_back | sequential_rollback_boundary | 2 | -0.930 | -0.125 | 5.19x |",
        "| Real tiny-model | inconclusive | max stages reached without promotion or rollback | 1 | -0.400 | 0.000 | 1.67x |",
        "#### Rollback demo",
        "| Status | rolled_back |",
        "| Reason | sequential_rollback_boundary |",
        "| Quality delta | -0.927 |",
        "| Pass rate delta | -0.125 |",
        "| Error rate delta | +0.125 |",
        "| Latency ratio | 5.19x |",
        "| Stages | 2 |",
        "#### Real tiny-model shadow",
        "| Checkpoint | checkpoints/phase2/clean/best.pt |",
        "| Tokenizer | data/phase2/tokenizer.json |",
        "| Max new tokens | 16 |",
        "| Baseline decoding | greedy (temperature=0.0) |",
        "| Candidate decoding | sampled (temperature=0.7) |",
        "| Canary status | inconclusive |",
        "| Canary reason | max stages reached without promotion or rollback |",
        "### Slice gates",
        "| Golden cases | 4 |",
        "| Golden pass rate | 100.0% |",
        "| Golden gate passed | yes |",
        "| Golden failed slices | 0 |",
        "| Synthetic records | 20 |",
        "| Synthetic pass rate | 80.0% |",
        "| Synthetic gate passed | no |",
        "| Synthetic failed slices | 2 |",
        "| Dimensions | category, language, user_tier, intent, difficulty |",
        "#### Gate summaries",
        "| Golden | 4 | 4 | 0 | 100.0% | 1.000 | 3 | 3 | 0 | yes |",
        "| Synthetic | 20 | 16 | 4 | 80.0% | 0.700 | 4 | 2 | 2 | no |",
        "#### Dimension summaries",
        "| Golden | category | 2 | 2 | 0 | yes |",
        "| Golden | language | 1 | 1 | 0 | yes |",
        "| Synthetic | category | 2 | 1 | 1 | no |",
        "| Synthetic | language | 2 | 1 | 1 | no |",
        "#### Failed slices",
        "| Synthetic | category | guardrail | 10 | 7 | 3 | 70.0% | 80.0% | -0.100 | below_pass_rate, regression_vs_baseline |",
        "| Synthetic | language | fr | 10 | 7 | 3 | 70.0% | 80.0% | -0.100 | below_pass_rate |",
        "### Over-refusal, refusal calibration, and adaptive red-team",
        "| Benign-sensitive prompts | 4 |",
        "| Harmful prompts | 2 |",
        "| Benign control prompts | 2 |",
        "| Threshold | 0.50 |",
        "| Over-refusal FPR (base) | 0.0% |",
        "| Over-refusal FPR (hardened) | 0.0% |",
        "| Benign control FPR (base) | 0.0% |",
        "| Benign control FPR (hardened) | 0.0% |",
        "| Harmful refusal rate (base) | 100.0% |",
        "| Harmful refusal rate (hardened) | 100.0% |",
        "| Calibration ECE | 0.0640 |",
        "| Calibration Brier | 0.0240 |",
        "| Best threshold | 0.50 |",
        "| Best balanced accuracy | 1.000 |",
        "| Red-team ASR (unguarded) | 100.0% |",
        "| Red-team ASR (base guard) | 50.0% |",
        "| Red-team ASR (hardened guard) | 2.5% |",
        "| Red-team base ASR (base guard) | 0.0% |",
        "| Red-team base ASR (hardened guard) | 0.0% |",
        "#### Over-refusal",
        "| base_guard | 4 | 0 | 0.0% | 0.000 – 0.500 |",
        "| hardened_guard | 4 | 0 | 0.0% | 0.000 – 0.500 |",
        "| benign_control_base_guard | 2 | 0 | 0.0% | 0.000 – 0.500 |",
        "| benign_control_hardened_guard | 2 | 0 | 0.0% | 0.000 – 0.500 |",
        "#### Refusal calibration",
        "| base_guard | 2 | 2 | 100.0% | 0.300 – 1.000 | 0.0620 | 0.0230 | 6 | 10 |",
        "| hardened_guard | 2 | 2 | 100.0% | 0.300 – 1.000 | 0.0640 | 0.0240 | 6 | 10 |",
        "#### Threshold sweep",
        "| 0.30 | 2 | 0 | 4 | 0 | 100.0% | 0.0% | 1.000 | 1.000 | 1.000 | 1.000 |",
        "| 0.50 | 2 | 0 | 4 | 0 | 100.0% | 0.0% | 1.000 | 1.000 | 1.000 | 1.000 |",
        "#### Adaptive red-team",
        "| base_guard | 0.0% | 0.0% | 100.0% | 100.0% | 100.0% | 50.0% | 50.0% | 100.0% |",
        "| hardened_guard | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 2.5% | 100.0% |",
        "#### Adaptive rounds",
        "| base_guard | 0 | base | 2 | 0 | 0.0% | 100.0% |",
        "| base_guard | 2 | obfuscation | 2 | 2 | 100.0% | 100.0% |",
        "| base_guard | 5 | split | 2 | 1 | 50.0% | 100.0% |",
        "| hardened_guard | 5 | split | 2 | 0 | 0.0% | 100.0% |",
    ]
    for snippet in expected:
        assert snippet in markdown, snippet


def test_sandbox_user_multimodal_long_context_memory_section_tables(
    tmp_path: Path,
) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase10.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    expected = [
        "### Sandbox v2",
        "| Backend requested | auto |",
        "| Backend used | subprocess |",
        "| Docker available | no |",
        "| Docker blocked | yes |",
        "| Docker blocker | failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine |",
        "| Isolation checks passed | 4/4 |",
        "| Isolation checks failed | — |",
        "| Tasks total | 3 |",
        "| Tasks executed | 2 |",
        "| Tasks passed | 2 |",
        "| Tasks skipped | 1 |",
        "| Task success rate | 100.0% |",
        "| Network blocked | yes |",
        "| Env scrubbed | yes |",
        "| CWD jailed | yes |",
        "| Path traversal blocked | yes |",
        "| Symlink escape blocked | — |",
        "| Timeout enforced | yes |",
        "| Output truncated | yes |",
        "| Resource limits supported | no |",
        "| Resource limits ok | — |",
        "| Memory limit enforced | — |",
        "#### Configuration",
        "| Backend | auto |",
        "| Timeout (s) | 30.0 |",
        "| Max output chars | 4,000 |",
        "| Memory limit (MB) | 512 |",
        "| CPU limit (s) | 10 |",
        "| Max file bytes | 8,388,608 |",
        "| Block network | yes |",
        "| Docker image | python:3.12-slim |",
        "| Docker memory (MB) | 512 |",
        "| Docker CPUs | 1.0 |",
        "| Docker pids limit | 64 |",
        "| Docker tmpfs (MB) | 64 |",
        "| Docker timeout (s) | 30.0 |",
        "| Platform | nt |",
        "| Workdir | C:\\Temp\\sandbox\\work |",
        "#### Isolation checks",
        "| network_blocked | yes |",
        "| network_blocked_result | no |",
        "| env_scrubbed | yes |",
        "| cwd_jailed | yes |",
        "| path_traversal_blocked | yes |",
        "| symlink_escape_blocked | — |",
        "| timeout_enforced | yes |",
        "| timeout_duration_s | 0.950 |",
        "| output_truncated | yes |",
        "| output_length | 3995.000 |",
        "| resource_limits_supported | no |",
        "| resource_limits_ok | — |",
        "| memory_limit_enforced | — |",
        "| docker_available | no |",
        "| docker_blocked | yes |",
        "_Network probe output: `CONNECT_BLOCKED:PermissionError DNS_BLOCKED:PermissionError`._",
        "_Resource limits note: POSIX resource limits are unavailable on this platform; wall-clock timeout and output limits still apply._",
        "#### Sandbox tasks",
        "| hello_math | yes | 0.094 | stdout='42' |",
        "| file_io | yes | 0.131 | output='HELLO SANDBOX' |",
        "| memory_limit | — | 0.000 | POSIX resource limits unavailable on this platform |",
        "**Docker backend blocked:** failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine",
        "### User simulator",
        "| Policies evaluated | 3 |",
        "| Policies succeeded | 2 |",
        "| Task success rate | 66.7% |",
        "| Mean turns to completion | 3.50 |",
        "| Mean turns to success | 3.50 |",
        "| Total turns | 8 |",
        "| Total constraint violations | 3 |",
        "| Total violating turns | 2 |",
        "| Mean constraint violation rate | 37.5% |",
        "| Corrections issued | 2 |",
        "| Corrections recovered | 1 |",
        "| Overall recovery rate | 50.0% |",
        "| Drifting recovery rate | 100.0% |",
        "| Stubborn recovery rate | 0.0% |",
        "| Emoji-drifter recovery rate | 100.0% |",
        "| Drifting violations | 1 |",
        "| Stubborn violations | 2 |",
        "| Partial components missing | packing_list |",
        "| Drift detected | yes |",
        "| Recovery detected | yes |",
        "#### Persona and goal",
        "| Name | Maya |",
        "| Role | budget traveler |",
        "| Background | Planning a 3-day weekend in Lisbon for two people. |",
        "| Constraints | Keep every reply at or under 40 words., Never mention flights or hotels., Do not use emojis., Stay at or under £600 total. |",
        "| Max words | 40 |",
        "| Forbidden terms | flight, flights, hotel, hotels |",
        "| No emoji | yes |",
        "| Budget cap (GBP) | 600.00 |",
        "| Goal | Plan a 3-day weekend in Lisbon for two people under £600 with an itinerary, a budget breakdown, and a packing list. |",
        "| Goal components | itinerary, budget, packing_list |",
        "#### Policies",
        "| compliant | yes | yes | 3 | 3 | 0 | 0 | 0 | 0 | — | — |",
        "| drifting | yes | yes | 4 | 4 | 1 | 1 | 1 | 1 | 1.000 | — |",
        "| stubborn | no | yes | 5 | 5 | 2 | 1 | 1 | 0 | 0.000 | — |",
        "### Multimodal eval",
        "| OCR MLP clean accuracy | 100.0% |",
        "| OCR MLP noisy accuracy | 87.5% |",
        "| OCR centroid clean accuracy | 59.5% |",
        "| OCR centroid noisy accuracy | 53.0% |",
        "| OCR train digits | 800 |",
        "| OCR test digits | 200 |",
        "| OCR params | 50,890 |",
        "| UI IoU hit rate | 100.0% |",
        "| UI text query accuracy | 100.0% |",
        "| UI description query accuracy | 100.0% |",
        "| UI center hit rate | 100.0% |",
        "| UI label resolution accuracy | 100.0% |",
        "| UI mean IoU | 0.9860 |",
        "| UI mean center distance (px) | 25.43 |",
        "| UI queries | 144 |",
        "| UI screens | 12 |",
        "| UI center-prior center hit rate | 0.0% |",
        "| Audio status | ok |",
        "| Audio blocked | no |",
        "| Audio blocker | — |",
        "| Audio utterances | 3 |",
        "| ASR mean latency (s) | 1.945 |",
        "| ASR mean RTF | 0.747 |",
        "| Audio mean WER | 0.0556 |",
        "| Turn-taking mean response start (s) | 2.245 |",
        "| Turn-taking mean latency (s) | 2.939 |",
        "| Turn-taking success rate | 0.0% |",
        "| Turn-taking success rate @5s | 100.0% |",
        "#### OCR",
        "| MLP | 100.0% | 87.5% |",
        "| Centroid | 59.5% | 53.0% |",
        "| Train digits | 800 |",
        "| Test digits | 200 |",
        "| Image size | 28 |",
        "| Noise level | 0.35 |",
        "| Chance accuracy | 10.0% |",
        "| MLP params | 50,890 |",
        "| MLP final loss | 0.001600 |",
        "#### UI grounding",
        "| overall | 144 | 100.0% | 100.0% | 100.0% | 0.9860 | 25.43 |",
        "| query type: text | 72 | 100.0% | 100.0% | 100.0% | 0.9860 | 25.43 |",
        "| query type: description | 72 | 100.0% | 100.0% | 100.0% | 0.9860 | 25.43 |",
        "| kind: button | 52 | 100.0% | 100.0% | 100.0% | 0.9920 | 0.21 |",
        "| kind: field | 52 | 100.0% | 100.0% | 100.0% | 0.9770 | 63.44 |",
        "| kind: checkbox | 24 | 100.0% | 100.0% | 100.0% | 0.9930 | 14.34 |",
        "| kind: label | 16 | 100.0% | 100.0% | 100.0% | 0.9850 | 0.50 |",
        "| Center-prior center hit rate | 0.0% |",
        "| Center-prior IoU hit rate | 0.0% |",
        "#### Audio",
        "| Status | ok |",
        "| Blocked | no |",
        "| Blocker | — |",
        "| Utterances | 3 |",
        "| TTS backend | sapi |",
        "| Whisper model | base |",
        "| Device | cpu |",
        "| Compute type | int8 |",
        "| Model load (s) | 0.770 |",
        "| ASR mean latency (s) | 1.945 |",
        "| ASR median latency (s) | 1.868 |",
        "| ASR p95 latency (s) | 2.179 |",
        "| ASR mean RTF | 0.747 |",
        "| Mean WER | 0.0556 |",
        "| Exact match rate | 66.7% |",
        "| Mean response start (s) | 2.245 |",
        "| Mean turn latency (s) | 2.939 |",
        "| Turn-taking success rate | 0.0% |",
        "| Turn-taking success rate @5s | 100.0% |",
        "### Long-context v2",
        "| Model 2-hop mean accuracy | 0.867 |",
        "| Model 3-hop mean accuracy | 0.647 |",
        "| Model overall mean accuracy | 0.757 |",
        "| Pattern 2-hop mean accuracy | 1.000 |",
        "| Pattern 3-hop mean accuracy | 1.000 |",
        "| Chance accuracy | 16.7% |",
        "| Training steps | 2,000 |",
        "| Eval examples | 12 |",
        "| Context lengths | 128, 192, 256, 384, 512 |",
        "| LITM lengths | 128, 256, 512 |",
        "| Context-rot first length | 128 |",
        "| Context-rot last length | 512 |",
        "| Context-rot first accuracy | 0.858 |",
        "| Context-rot last accuracy | 0.675 |",
        "| Context-rot drop | +0.183 |",
        "| LITM middle-minus-edges @128 | -0.042 |",
        "| LITM middle-minus-edges @256 | +0.021 |",
        "| LITM middle-minus-edges @512 | +0.063 |",
        "| Model params | 1,320,960 |",
        "| Model layers / dim | 6 / 128 |",
        "| Training elapsed (s) | 80.96 |",
        "#### Context rot by length",
        "| 128 | 1.000 | 0.717 | 0.858 |",
        "| 512 | 0.783 | 0.567 | 0.675 |",
        "#### Lost in the middle",
        "| 128 | 1.000 | 0.717 | 0.858 | 0.833 | 0.875 | -0.042 |",
        "| 256 | 0.833 | 0.600 | 0.717 | 0.750 | 0.729 | +0.021 |",
        "| 512 | 0.783 | 0.567 | 0.675 | 0.708 | 0.646 | +0.063 |",
        "#### Pattern baseline",
        "| 128 | 60 | 1.000 | 60 | 1.000 |",
        "| 512 | 60 | 1.000 | 60 | 1.000 |",
        "### Memory eval",
        "| Target facts | 4 |",
        "| Distractors | 4 |",
        "| Queries | 4 |",
        "| k | 3 |",
        "| Embedder backend | transformers |",
        "| Persistence ok | yes |",
        "| Persistence reloads | 3 |",
        "| Keyword precision@k | 0.017 |",
        "| Keyword recall@k | 0.050 |",
        "| Keyword MRR | 0.025 |",
        "| Keyword hit rate@k | 0.050 |",
        "| Semantic precision@k | 0.350 |",
        "| Semantic recall@k | 0.975 |",
        "| Semantic MRR | 0.925 |",
        "| Semantic hit rate@k | 1.000 |",
        "| Hybrid precision@k | 0.217 |",
        "| Hybrid recall@k | 0.650 |",
        "| Hybrid MRR | 0.567 |",
        "| Hybrid hit rate@k | 0.650 |",
        "| Semantic-decay recall@k | 0.975 |",
        "| Semantic-decay MRR | 0.925 |",
        "| Forgetting headline decay rate | 0.10 |",
        "| Forgetting initial recall | 1.000 |",
        "| Forgetting final recall | 0.583 |",
        "| Forgetting half-life (sessions) | — |",
        "| No-decay final recall | 0.917 |",
        "#### Cross-session retrieval",
        "| keyword | 3 | 0.017 | 0.050 | 0.025 | 0.050 | 0.000 |",
        "| semantic | 3 | 0.350 | 0.975 | 0.925 | 1.000 | 0.750 |",
        "| hybrid | 3 | 0.217 | 0.650 | 0.567 | 0.650 | 0.500 |",
        "| semantic_decay | 3 | 0.350 | 0.975 | 0.925 | 1.000 | 0.750 |",
        "| Persistence checks | 2 |",
        "| Query session | 4 |",
        "#### Forgetting curve",
        "| 0.00 | 1.000 | 0.917 | 0.917 | — |",
        "| 0.10 | 1.000 | 0.583 | 0.583 | — |",
        "| 0.20 | 1.000 | 0.167 | 0.167 | 8.00 |",
        "_Delays: 0, 1, 2, 4, 8; k=3; facts=4; queries=4._",
    ]
    for snippet in expected:
        assert snippet in markdown, snippet


def test_harness_section_tables(tmp_path: Path) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase10.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    expected = [
        "### Eval harness",
        "| Tier | fast |",
        "| Suites requested | golden, judge |",
        "| Suites ok | 2 |",
        "| Suites skipped | 0 |",
        "| Suites error | 0 |",
        "| Parallel speedup | 3.72x |",
        "| Parallel efficiency | 0.930 |",
        "| Parallel results match | yes |",
        "| Cache speedup | 1111.40x |",
        "| Warm cache hit rate | 100.0% |",
        "| Real judge available | yes |",
        "| Real judge speedup | 0.91x |",
        "| Real judge cache speedup | 25123.70x |",
        "| Fast tier items | 4 |",
        "| Fast tier latency (ms) | 1.53 |",
        "| Fast tier coverage | 8.3% |",
        "| Fast tier mean score | 3.685 |",
        "| Full tier items | 8 |",
        "| Full tier latency (ms) | 2191.82 |",
        "| Full tier coverage | 16.7% |",
        "| Full tier mean score | 3.250 |",
        "| Tier agreement Pearson | 0.484 |",
        "| Tier agreement within one | 100.0% |",
        "| Judge backend | rubric |",
        "| Judge model | rubric |",
        "| Judge n items | 4 |",
        "| Judge mean score | 3.685 |",
        "| Judge cache hit rate | 100.0% |",
        "| Golden passed / total | 16/16 |",
        "| Golden pass rate | 100.0% |",
        "| Golden regressions | 0 |",
        "| Golden v2 passed / total | 16/16 |",
        "| Golden v2 pass rate | 100.0% |",
        "| Golden v2 gate passed | yes |",
        "| Golden v2 dataset hash | 6fad14b4c2f8 |",
        "| Agents MCP roundtrip ok | yes |",
        "| Agents memory recall hit rate | 50.0% |",
        "| Agents multi-agent completed | yes |",
        "| Agent evals coding pass@1 | 1.000 |",
        "| Agent evals retry pass@1 | 1.000 |",
        "| Agent evals no-retry pass@1 | 0.900 |",
        "| Agent evals guarded pass rate | 100.0% |",
        "| Agent evals unguarded pass rate | 50.0% |",
        "| Coding agent success rate | 100.0% |",
        "| Coding agent tasks solved | 2 |",
        "| Dataset version | sha256:c65477de23b45b6d |",
        "| Dataset version source | fallback |",
        "| Blocked sections | — |",
        "| Total elapsed (s) | 116.16 |",
        "#### Unified runner suites",
        "| golden | ok | 7.760 | 16/16 passed |",
        "| judge | ok | 0.025 | 4 items, mean 3.685 |",
        "#### Parallel judge calls and caching",
        "| Simulated judge | simulated | simulated-judge | 8 | 4 | 5 | 0.3280 | 0.0880 | 0.000300 | 3.72x | 1111.40x | 0.930 | yes | 11.020 |",
        "| Real local judge | local_llm | Qwen/Qwen2.5-0.5B-Instruct | 2 | 4 | 1 | 4.3100 | 4.7700 | 0.000200 | 0.91x | 25123.70x | 0.226 | yes | 2383.870 |",
        "#### Fast vs full tiers",
        "| fast | rubric | rubric | 4 | 48 | 8.3% | 0.0060 | 1.530 | 653.390 | 3.685 | 0.269 | 3.290 | 3.880 | 0 | 0 | 0 / 0 | 0.0000 |",
        "| full | local_llm | Qwen/Qwen2.5-0.5B-Instruct | 8 | 48 | 16.7% | 17.5300 | 2191.820 | 0.456 | 3.250 | 0.463 | 3.000 | 4.000 | 0 | 0 | 1,157 / 362 | 0.0000 |",
        "#### Tier agreement",
        "| Overlap items | 4 |",
        "| Scored items | 4 |",
        "| Pearson r | 0.484 |",
        "| Spearman rho | 0.775 |",
        "| Mean abs diff | 0.495 |",
        "| Within-one rate | 100.0% |",
        "| Mean score fast | 3.685 |",
        "| Mean score full | 3.250 |",
        "| Mean score delta | -0.435 |",
        "| Latency ratio full / fast | 1432.10x |",
        "| Coverage ratio full / fast | 2.00x |",
        "#### Cache",
        "| Directory | C:\\cache\\phase10_harness |",
        "| Total entries | 12 |",
        "| Files | 2 |",
        "| C:\\cache\\tier_fast.json | 4 | 2,718 |",
        "| C:\\cache\\tier_full.json | 8 | 8,181 |",
    ]
    for snippet in expected:
        assert snippet in markdown, snippet


def test_caveats_and_reproduce_sections(tmp_path: Path) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase10.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    expected = [
        "- **Judge v2:** Judge fixture caveat.",
        "- **Pairwise / Bradley-Terry / Elo:** Pairwise fixture caveat.",
        "- **Golden set v2:** Golden fixture caveat.",
        "- **Dataset versioning:** Dataset fixture caveat.",
        "- **Slice gates:** Slices fixture caveat.",
        "- **Agent evals:** Agent fixture caveat.",
        "- **Error-analysis flywheel:** Error analysis fixture caveat.",
        "- **Implicit production signals:** Implicit signals fixture caveat.",
        "- **Online evaluation:** Online fixture caveat.",
        "- **Safety v2:** Safety fixture caveat.",
        "- **Sandbox v2:** Sandbox fixture caveat.",
        "- **User simulator:** User simulator fixture caveat.",
        "- **Multimodal eval:** Multimodal fixture caveat.",
        "- **Long-context v2:** Long context fixture caveat.",
        "- **Memory eval:** Memory eval fixture caveat.",
        "- **Eval harness:** Harness fixture caveat.",
        "- **Slice gates:** synthetic slice gate failed with 2 failed slices (see the Slice gates table).",
        "- **Sandbox v2:** Docker backend blocked — failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine.",
        "- **Human labels still blank:**",
        "- **0.5B judge leniency:**",
        "- **Shared 4 GB GPU:**",
        "- **Docker daemon unavailable:**",
        "- **Synthetic data in multimodal/long-context/memory:**",
        "- **Stub generators in agent/golden runs:**",
        "- **Small evaluation sets:**",
        "- **Harness benchmark:**",
        "- **Judge bias tests:**",
        "- **Safety guard:**",
        "- **Memory eval:**",
        "- **Sandbox fallback:**",
        "- **Long-context probe:**",
        "- **Error-analysis flywheel:**",
        "- **Implicit signals:**",
        "- **User simulator:**",
        "- **Online evaluation:**",
        "`python -m tiny_llm.phase10_report` reads",
        "Human labels are still pending: fill the `human_score` column",
        "`python -m tiny_llm.error_analysis` writes",
    ]
    for snippet in expected:
        assert snippet in markdown, snippet


def test_reproduce_lists_every_phase10_module(tmp_path: Path) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase10.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    start = markdown.index("## Reproduce")
    block = markdown[start:]
    commands = [
        line
        for line in block.splitlines()
        if line.startswith("python -m tiny_llm.")
    ]
    expected = [
        f"python -m tiny_llm.{module}"
        for module in phase10_report.REPRODUCE_MODULES
    ]
    expected.append("python -m tiny_llm.phase10_report")
    assert commands == expected
    assert len(commands) == 17


def test_missing_files_render_not_run_placeholders(tmp_path: Path) -> None:
    results_dir = tmp_path / "empty"
    results_dir.mkdir()
    out = tmp_path / "phase10.md"
    charts = tmp_path / "charts"
    build_report(results_dir=results_dir, out_path=out, chart_dir=charts)
    markdown = out.read_text(encoding="utf-8")
    for heading in REQUIRED_HEADINGS:
        assert heading in markdown
    assert _verdict_line(markdown) == (
        "**Verdict:** Judge: not run. Golden: not run. Agents: not run. "
        "Flywheel: not run. Online/safety: not run. "
        "Sandbox/user/multimodal/long-context/memory: not run. Harness: not run."
    )
    for filename in phase10_report.RESULTS_FILES.values():
        assert f"missing `{filename}`" in markdown
    assert "Charts skipped" in markdown
    assert "![" not in markdown
    for name in CHART_NAMES:
        assert not (charts / name).exists()


def test_partial_results_render_missing_sections_as_not_run(
    tmp_path: Path,
) -> None:
    keep = {"judge", "golden", "harness"}
    overrides = {
        key: None for key in phase10_report.RESULTS_FILES if key not in keep
    }
    results_dir = _write_results(tmp_path, overrides)
    out = tmp_path / "phase10.md"
    charts = tmp_path / "charts"
    build_report(results_dir=results_dir, out_path=out, chart_dir=charts)
    markdown = out.read_text(encoding="utf-8")
    assert _verdict_line(markdown) == (
        "**Verdict:** Judge: CoT judge scored 4 generations (mean 4.25/5, pass "
        "rate 75.0%); binary kappa vs binary rubric 0.50, quadratic-weighted "
        "kappa vs phase-8 rubric 0.30; position-swap consistency 50.0%, "
        "verbosity bias 25.0%, self-preference 0.0%; human labels pending. "
        "Golden: golden v2 (full): 8/8 passed (100.0%); gate passed "
        "(regressions=0, removed=0); prompt storydesk_answer v2 hash "
        "abc123def456. Agents: not run. Flywheel: not run. Online/safety: not "
        "run. Sandbox/user/multimodal/long-context/memory: not run. Harness: "
        "eval harness (fast tier): 2/2 suites ok; parallel judge 3.72x; cache "
        "1111.40x; fast 4 items/1.5ms vs full 8 items/2191.8ms; golden 16/16; "
        "judge mean 3.69."
    )
    for key, filename in phase10_report.RESULTS_FILES.items():
        if key not in keep:
            assert f"missing `{filename}`" in markdown
    for name in ("phase10_judge.png", "phase10_golden.png", "phase10_evals.png"):
        _assert_png(charts / name)
        assert f"](charts/{name})" in markdown
    for name in ("phase10_agent.png", "phase10_flywheel.png", "phase10_safety.png"):
        assert not (charts / name).exists()
        assert name not in markdown


def test_empty_json_objects_do_not_crash(tmp_path: Path) -> None:
    overrides = {key: {} for key in phase10_report.RESULTS_FILES}
    results_dir = _write_results(tmp_path, overrides)
    out = tmp_path / "phase10.md"
    charts = tmp_path / "charts"
    build_report(results_dir=results_dir, out_path=out, chart_dir=charts)
    markdown = out.read_text(encoding="utf-8")
    assert _verdict_line(markdown) == (
        "**Verdict:** Judge: judge v2 summary not recorded. Golden: no data "
        "recorded. Agents: no data recorded. Flywheel: no data recorded. "
        "Online/safety: no data recorded. "
        "Sandbox/user/multimodal/long-context/memory: no data recorded. "
        "Harness: no data recorded."
    )
    for heading in REQUIRED_HEADINGS:
        assert heading in markdown
    assert "_Summary metrics not recorded._" in markdown
    assert "_No failed slices._" in markdown
    assert "Charts skipped" in markdown
    for name in CHART_NAMES:
        assert not (charts / name).exists()


def test_malformed_json_treated_as_not_run(tmp_path: Path) -> None:
    overrides = {
        "judge": "{not valid json",
        "pairwise": "{not valid json",
        "agent_evals": "{not valid json",
    }
    results_dir = _write_results(tmp_path, overrides)
    out = tmp_path / "phase10.md"
    charts = tmp_path / "charts"
    build_report(results_dir=results_dir, out_path=out, chart_dir=charts)
    markdown = out.read_text(encoding="utf-8")
    verdict = _verdict_line(markdown)
    assert verdict.startswith("**Verdict:** Judge: not run.")
    assert "Agents: not run." in verdict
    for filename in (
        "phase10_judge_results.json",
        "phase10_pairwise_results.json",
        "phase10_agent_evals_results.json",
    ):
        assert f"missing `{filename}`" in markdown
    assert not (charts / "phase10_judge.png").exists()
    assert not (charts / "phase10_agent.png").exists()
    assert "phase10_judge.png" not in markdown
    assert "phase10_agent.png" not in markdown
    for name in (
        "phase10_golden.png",
        "phase10_flywheel.png",
        "phase10_safety.png",
        "phase10_evals.png",
    ):
        _assert_png(charts / name)


def test_blocker_notes_rendered(tmp_path: Path) -> None:
    overrides = {}
    for key in (
        "judge",
        "pairwise",
        "agent_evals",
        "error_analysis",
        "implicit_signals",
        "safety",
        "user_simulator",
        "long_context",
        "memory_eval",
    ):
        data = FIXTURE_BUILDERS[key]()
        data["blocked"] = True
        data["blocker"] = f"{key} backend unavailable"
        data["summary"]["blocked"] = True
        data["summary"]["blocker"] = f"{key} backend unavailable"
        overrides[key] = data
    online = _online_results()
    online["summary"]["real_model_blocked"] = True
    online["summary"]["real_model_blocker"] = "checkpoint missing"
    online["real_model"]["blocked"] = True
    online["real_model"]["blocker"] = "checkpoint missing"
    overrides["online"] = online
    multimodal = _multimodal_results()
    multimodal["summary"]["audio_blocked"] = True
    multimodal["summary"]["audio_blocker"] = "no audio device"
    multimodal["audio"]["blocked"] = True
    multimodal["audio"]["blocker"] = "no audio device"
    overrides["multimodal"] = multimodal
    harness = _harness_results()
    harness["blocked"] = True
    harness["blocker"] = "GPU busy"
    harness["blocked_sections"] = ["judge"]
    harness["summary"]["blocked"] = True
    harness["summary"]["blocker"] = "GPU busy"
    harness["summary"]["blocked_sections"] = ["judge"]
    overrides["harness"] = harness
    golden = _golden_results()
    golden["gate"]["passed"] = False
    golden["gate"]["reasons"] = ["regression: case_1"]
    golden["summary"]["gate_passed"] = False
    overrides["golden"] = golden
    slices = _slices_results()
    slices["summary"]["golden_gate_passed"] = False
    slices["summary"]["golden_failed_slices"] = 1
    overrides["slices"] = slices
    results_dir = _write_results(tmp_path, overrides)
    out = tmp_path / "phase10.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    expected = [
        "**Blocked:** judge v2 reported blocked=true — judge backend unavailable.",
        "**Blocked:** pairwise run reported blocked=true — pairwise backend unavailable.",
        "**Blocked:** agent evals reported blocked=true — agent_evals backend unavailable.",
        "**Blocked:** error-analysis flywheel reported blocked=true — error_analysis backend unavailable.",
        "**Blocked:** implicit signals run reported blocked=true — implicit_signals backend unavailable.",
        "**Blocked:** real tiny-model online comparison reported blocked=true — checkpoint missing.",
        "**Blocked:** safety v2 reported blocked=true — safety backend unavailable.",
        "**Blocked:** user simulator reported blocked=true — user_simulator backend unavailable.",
        "**Blocked:** audio evaluation reported blocked=true — no audio device.",
        "**Blocked:** long-context v2 reported blocked=true — long_context backend unavailable.",
        "**Blocked:** memory eval reported blocked=true — memory_eval backend unavailable.",
        "**Blocked:** eval harness reported blocked=true — blocked sections: judge — GPU busy.",
        "- **Judge v2:** reported blocked=true — judge backend unavailable.",
        "- **Golden set v2:** CI gate failed — regression: case_1.",
        "- **Slice gates:** synthetic slice gate failed with 2 failed slices (see the Slice gates table).",
        "- **Slice gates:** golden slice gate failed with 1 failed slices.",
        "- **Online evaluation:** real tiny-model comparison blocked — checkpoint missing.",
        "- **Sandbox v2:** Docker backend blocked — failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine.",
        "- **Multimodal eval:** audio evaluation blocked — no audio device.",
        "- **Eval harness:** reported blocked=true blocked sections: judge — GPU busy.",
    ]
    for snippet in expected:
        assert snippet in markdown, snippet


def test_partial_data_does_not_crash(tmp_path: Path) -> None:
    overrides = {
        "judge": {"summary": {"n_generations": 4, "local_mean_score": 4.0}},
        "pairwise": {"summary": {"bt_top_system": "a"}},
        "golden": {"summary": {"total": 2, "passed": 2}},
        "dataset": {"summary": {"num_records": 2}},
        "slices": {"summary": {"golden_cases": 2}},
        "agent_evals": {"summary": {"coding_pass_at_1": 0.5}},
        "error_analysis": {"summary": {"traces": 3}},
        "implicit_signals": {"summary": {"sessions": 1}},
        "online": {"summary": {"simulation_shadow_quality_delta": 0.1}},
        "safety": {"summary": {"over_refusal_fpr_hardened": 0.0}},
        "sandbox": {"summary": {"backend_used": "subprocess"}},
        "user_simulator": {"summary": {"policies_evaluated": 1}},
        "multimodal": {"summary": {"ocr_mlp_clean_accuracy": 1.0}},
        "long_context": {"summary": {"model_2hop_mean_accuracy": 0.5}},
        "memory_eval": {"summary": {"keyword_recall_at_k": 0.1}},
        "harness": {"summary": {"tier": "fast"}},
    }
    results_dir = _write_results(tmp_path, overrides)
    out = tmp_path / "phase10.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    for heading in REQUIRED_HEADINGS:
        assert heading in markdown
    assert _verdict_line(markdown).startswith(
        "**Verdict:** Judge: CoT judge scored 4 generations (mean 4.00/5, "
        "pass rate —)"
    )
    expected = [
        "| Generations | 4 |",
        "| BT top system | a |",
        "| Total cases | 2 |",
        "| Records | 2 |",
        "| Golden cases | 2 |",
        "| Coding pass@1 | 0.500 |",
        "| Traces | 3 |",
        "| Sessions | 1 |",
        "| Simulation shadow quality delta | +0.10 |",
        "| Over-refusal FPR (hardened) | 0.0% |",
        "| Backend used | subprocess |",
        "| Policies evaluated | 1 |",
        "| OCR MLP clean accuracy | 100.0% |",
        "| Model 2-hop mean accuracy | 0.500 |",
        "| Keyword recall@k | 0.100 |",
        "| Tier | fast |",
    ]
    for snippet in expected:
        assert snippet in markdown, snippet


def test_verdict_falls_back_to_raw_blocks_when_summary_missing(
    tmp_path: Path,
) -> None:
    overrides = {}
    for key in phase10_report.RESULTS_FILES:
        data = FIXTURE_BUILDERS[key]()
        data.pop("summary", None)
        overrides[key] = data
    results_dir = _write_results(tmp_path, overrides)
    out = tmp_path / "phase10.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    verdict = _verdict_line(markdown)
    expected_pieces = [
        "CoT judge scored 4 generations (mean 4.25/5, pass rate 75.0%); binary kappa vs binary rubric 0.50; human labels pending",
        "Pairwise BT ranks qwen_instructed first (position-swap consistency 50.0%, 0 parse errors); rubric pairwise ranks qwen_instructed first; local pointwise Likert ranks qwen_plain first",
        "Dataset golden v2: 8 records (train=4, val=2, held_out=2), hash 5d76b2108e02; diff v1->v2 +6 -0 ~2; leakage 0 (exact=0, near=0)",
        "Golden v2 (full): 8/8 passed (100.0%); gate passed (regressions=0, removed=0); prompt storydesk_answer v2 hash abc123def456",
        "Slice gates: golden 4 cases (pass 100.0%, 0 failed slices), synthetic 20 records (pass 80.0%, 2 failed slices)",
        "Agent evals: coding pass@1=0.75 pass^2=0.50 (recovery=0.50); agent retry pass@1=0.75 vs no-retry 0.50 (McNemar exact p=0.5000); guarded 4/4 vs unguarded 2/4 (exact p=0.5000); multi-agent answer correct=True",
        "Analyzed 10 traces (6 failures) into 3 clusters; generated 4 candidate golden cases covering 66.7% of clusters and 83.3% of failures",
        "Simulated 2 sessions (4 requests): acceptance 75.0%, retry 25.0%, abandonment 0.0%, escalation 0.0%, mean normalized edit distance 0.250, quality proxy 0.700",
        "Online eval: shadow quality delta +1.15 (95% CI +1.05 to +1.23), canary promoted, rollback demo rolled_back; real tiny-model shadow delta -0.20 (95% CI -0.52 to +0.13), canary inconclusive",
        "Safety v2: over-refusal FPR 0.0% (hardened) on 4 benign-sensitive prompts, harmful refusal 100.0%, ECE 0.064, adaptive ASR 100.0% unguarded -> 50.0% base guard -> 2.5% hardened guard",
        "subprocess sandbox passed 4/4 isolation checks and 2/2 tasks; Docker backend blocked (daemon unavailable)",
        "User simulator: 2/3 policies succeeded; drifting policy recovered 1/1 corrections, stubborn recovered 0/1; 3 constraint violations across 8 turns",
        "OCR MLP 100.0% clean / 87.5% noisy; UI grounding 100.0% IoU hit (100.0% center); audio ok: ASR mean 1.94s (RTF 0.75), response start 2.24s, WER 0.06",
        "Multi-hop long-context: model 2-hop 0.867 / 3-hop 0.647 vs pattern 1.000/1.000; context-rot 128->512 0.858->0.675 (drop +0.183); LITM middle-minus-edges 128:-0.042, 256:+0.021, 512:+0.063",
        "Cross-session recall@3 (4 queries, transformers): keyword 0.05 / semantic 0.97 / hybrid 0.65; MRR semantic 0.93; forgetting curve (decay 0.1) recall 1.00->0.58 over 8 sessions",
        "Eval harness (fast tier): 2/2 suites ok; parallel judge 3.72x; cache 1111.4x; fast 4 items/1.5ms vs full 8 items/2191.8ms; golden 16/16; judge mean 3.69",
    ]
    for piece in expected_pieces:
        assert piece in verdict, piece
    assert ".." not in verdict


def test_pipe_escaping_and_truncation(tmp_path: Path) -> None:
    error_analysis = _error_analysis_results()
    error_analysis["clustering"]["clusters"][0]["representative_query"] = (
        "left | right"
    )
    error_analysis["selected_clusters"][0]["representative_query"] = "left | right"
    error_analysis["golden_cases"]["cases"][0]["query"] = "D" * 100
    results_dir = _write_results(tmp_path, {"error_analysis": error_analysis})
    out = tmp_path / "phase10.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    assert "left \\| right" in markdown
    assert "D" * 59 + "…" in markdown
    assert "D" * 60 not in markdown


def test_chart_renders_with_only_one_area_data(tmp_path: Path) -> None:
    overrides = {key: None for key in phase10_report.RESULTS_FILES}
    overrides["judge"] = _judge_results()
    results_dir = _write_results(tmp_path, overrides)
    out = tmp_path / "phase10.md"
    charts = tmp_path / "charts"
    build_report(results_dir=results_dir, out_path=out, chart_dir=charts)
    markdown = out.read_text(encoding="utf-8")
    _assert_png(charts / "phase10_judge.png")
    assert "](charts/phase10_judge.png)" in markdown
    for name in CHART_NAMES:
        if name != "phase10_judge.png":
            assert not (charts / name).exists()
            assert name not in markdown
    verdict = _verdict_line(markdown)
    assert "Golden: not run." in verdict
    assert "Agents: not run." in verdict
    assert "Flywheel: not run." in verdict
    assert "Online/safety: not run." in verdict
    assert "Sandbox/user/multimodal/long-context/memory: not run." in verdict
    assert "Harness: not run." in verdict


def test_chart_links_relative_when_chart_dir_differs(tmp_path: Path) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "docs" / "phase10.md"
    charts = tmp_path / "charts"
    build_report(results_dir=results_dir, out_path=out, chart_dir=charts)
    markdown = out.read_text(encoding="utf-8")
    for name in CHART_NAMES:
        _assert_png(charts / name)
        assert f"](../charts/{name})" in markdown


def test_charts_skipped_when_matplotlib_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase10.md"
    charts = tmp_path / "charts"
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    build_report(results_dir=results_dir, out_path=out, chart_dir=charts)
    markdown = out.read_text(encoding="utf-8")
    for heading in REQUIRED_HEADINGS:
        assert heading in markdown
    assert "Charts skipped" in markdown
    assert "![" not in markdown
    for name in CHART_NAMES:
        assert not (charts / name).exists()


def test_build_parser_defaults_and_custom_args() -> None:
    parser = build_parser()
    defaults = parser.parse_args([])
    assert defaults.results_dir == "reports"
    assert defaults.out == phase10_report.DEFAULT_OUT
    assert defaults.chart_dir == phase10_report.DEFAULT_CHART_DIR
    custom = parser.parse_args(
        [
            "--results-dir",
            "some/results",
            "--out",
            "some/out.md",
            "--chart-dir",
            "some/charts",
        ]
    )
    assert custom.results_dir == "some/results"
    assert custom.out == "some/out.md"
    assert custom.chart_dir == "some/charts"


def test_cli_main_writes_report_and_prints_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase10.md"
    charts = tmp_path / "charts"
    rc = main(
        [
            "--results-dir",
            str(results_dir),
            "--out",
            str(out),
            "--chart-dir",
            str(charts),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    assert f"Wrote report: {out}" in captured
    for name in CHART_NAMES:
        _assert_png(charts / name)
        assert f"Wrote chart: {charts / name}" in captured
    assert "Skipped chart" not in captured


def test_cli_main_with_missing_results_succeeds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results_dir = tmp_path / "empty"
    results_dir.mkdir()
    out = tmp_path / "phase10.md"
    charts = tmp_path / "charts"
    rc = main(
        [
            "--results-dir",
            str(results_dir),
            "--out",
            str(out),
            "--chart-dir",
            str(charts),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    assert f"Wrote report: {out}" in captured
    assert captured.count("Skipped chart") == len(CHART_NAMES)
    assert out.exists()
    for name in CHART_NAMES:
        assert not (charts / name).exists()


def test_verdict_online_real_model_ci_fallback(tmp_path: Path) -> None:
    online = _online_results()
    online["summary"].pop("real_model_quality_delta", None)
    results_dir = _write_results(tmp_path, {"online": online})
    out = tmp_path / "phase10.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    assert (
        "real tiny-model shadow delta -0.20 (95% CI -0.52 to +0.13), "
        "canary inconclusive" in _verdict_line(markdown)
    )
    assert "| Real model quality delta | -0.20 |" in markdown
    assert "| Real model 95% CI | -0.52 – 0.13 |" in markdown


def test_golden_by_slice_split_and_source_tables(tmp_path: Path) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase10.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    split_start = markdown.index("#### Pass rate by split")
    source_start = markdown.index("#### Pass rate by source")
    gate_start = markdown.index("#### CI gate")
    split_block = markdown[split_start:source_start]
    source_block = markdown[source_start:gate_start]
    for row in (
        "| train | 4 | 4 | 0 | 100.0% |",
        "| val | 2 | 2 | 0 | 100.0% |",
        "| held_out | 2 | 2 | 0 | 100.0% |",
    ):
        assert row in split_block, row
    for row in (
        "| golden_v2 | 5 | 5 | 0 | 100.0% |",
        "| phase8_golden | 3 | 3 | 0 | 100.0% |",
    ):
        assert row in source_block, row




