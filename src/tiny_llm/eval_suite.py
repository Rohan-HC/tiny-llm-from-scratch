"""One-command Phase 5 evaluation suite runner.

Runs the full evaluation battery against a base checkpoint and its LoRA
adapter: perplexity, name-extraction accuracy, sampled generations scored by
an LLM (or deterministic rubric) judge, calibration (ECE/MCE), a failure
taxonomy, and an optional multi-seed sweep. Results are written to JSON and
rendered into the Phase 5 markdown report.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from collections.abc import Sequence
from pathlib import Path

import torch

from .calibration import next_token_calibration, task_calibration
from .evals import (
    bootstrap_ci,
    evaluate_generation,
    evaluate_name_task,
    evaluate_perplexity,
    load_prompts_from_text,
)
from .failures import build_failure_taxonomy
from .generate import load_model
from .judge import judge_available, judge_responses, make_judge
from .lora import apply_lora, count_trainable_params, load_lora
from .phase5_report import build_report
from .seed_sweep import run_seed_sweep
from .tasks import build_name_task
from .tokenizer import BPETokenizer
from .utils import resolve_device

DEFAULT_CHECKPOINT = "checkpoints/phase2/clean/best.pt"
DEFAULT_TOKENIZER = "data/phase2/tokenizer.json"
DEFAULT_DATA_DIR = "data/phase2/clean"
DEFAULT_CLEANED_DIR = "data/cleaned"
DEFAULT_LORA_ADAPTER = "checkpoints/phase3/lora/adapter.pt"
DEFAULT_RESULTS = "reports/phase5_results.json"
DEFAULT_REPORT = "reports/phase5.md"
DEFAULT_CHART_DIR = "reports"
DEFAULT_SEED_SWEEP_DIR = "checkpoints/phase5"


def _parse_seed_list(value: str) -> tuple[int, ...]:
    seeds: list[int] = []
    for part in str(value).split(","):
        part = part.strip()
        if not part:
            continue
        try:
            seeds.append(int(part))
        except ValueError as exc:
            raise ValueError(f"invalid seed {part!r} in {value!r}") from exc
    if not seeds:
        raise ValueError(f"seed list must not be empty: {value!r}")
    return tuple(seeds)


def _reproduce_command(
    *,
    checkpoint,
    tokenizer_path,
    data_dir,
    cleaned_dir,
    lora_adapter,
    results_path,
    report_path,
    chart_dir,
    device,
    seed,
    max_batches,
    n_bins,
    judge_backend,
    generation_prompts,
    generation_seeds,
    generation_tokens,
    train_seeds,
    seed_steps,
    skip_seed_sweep,
    force_train,
    render_report,
) -> str:
    parts = [
        "python -m tiny_llm.eval_suite",
        f"--checkpoint {checkpoint}",
        f"--tokenizer {tokenizer_path}",
        f"--data-dir {data_dir}",
        f"--cleaned-dir {cleaned_dir}",
        f"--lora-adapter {lora_adapter}",
        f"--results {results_path}",
        f"--report {report_path}",
        f"--chart-dir {chart_dir}",
        f"--device {device}",
        f"--seed {seed}",
        f"--max-batches {max_batches}",
        f"--n-bins {n_bins}",
        f"--judge-backend {judge_backend}",
        f"--generation-prompts {generation_prompts}",
        "--generation-seeds "
        + ",".join(str(int(value)) for value in generation_seeds),
        f"--generation-tokens {generation_tokens}",
        "--train-seeds " + ",".join(str(int(value)) for value in train_seeds),
        f"--seed-steps {seed_steps}",
    ]
    if skip_seed_sweep:
        parts.append("--skip-seed-sweep")
    if force_train:
        parts.append("--force-train")
    if not render_report:
        parts.append("--no-report")
    return " ".join(parts)


def _dimension_means(records: list[dict]) -> dict[str, float]:
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for record in records:
        judge = record.get("judge") or {}
        for name, value in (judge.get("dimensions") or {}).items():
            sums[name] = sums.get(name, 0.0) + float(value)
            counts[name] = counts.get(name, 0) + 1
    return {
        name: sums[name] / counts[name]
        for name in sorted(sums)
        if counts[name] > 0
    }


def _judge_info(judge, judge_backend: str, n_judged: int) -> dict:
    info = judge_available(judge_backend)
    backend = info["backend"]
    llm_available = bool(info["llm_configured"])
    llm_note = info["reason"]
    if backend == "rubric":
        llm_available = False
        llm_note = (
            "no valid LLM judge API key configured; deterministic rubric "
            "judge used"
        )
    return {
        "backend": backend,
        "llm_available": llm_available,
        "llm_note": llm_note,
        "model": getattr(judge, "model", None),
        "n_judged": int(n_judged),
    }


def run_eval_suite(
    checkpoint: str | Path = DEFAULT_CHECKPOINT,
    tokenizer_path: str | Path = DEFAULT_TOKENIZER,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    cleaned_dir: str | Path = DEFAULT_CLEANED_DIR,
    lora_adapter: str | Path = DEFAULT_LORA_ADAPTER,
    results_path: str | Path = DEFAULT_RESULTS,
    report_path: str | Path = DEFAULT_REPORT,
    chart_dir: str | Path = DEFAULT_CHART_DIR,
    device: str | torch.device = "auto",
    seed: int = 1337,
    max_batches: int = 50,
    n_bins: int = 10,
    judge_backend: str = "rubric",
    generation_prompts: int = 16,
    generation_seeds: Sequence[int] = (1337, 1338, 1339),
    generation_tokens: int = 48,
    train_seeds: Sequence[int] = (1337, 1338, 1339),
    seed_steps: int = 3000,
    skip_seed_sweep: bool = False,
    force_train: bool = False,
    render_report: bool = True,
) -> dict:
    """Run the full Phase 5 evaluation suite and write results and report.

    Loads the base checkpoint and, when present, its LoRA adapter; evaluates
    name-extraction accuracy, perplexity, sampled generations with judge
    scores, calibration, and a failure taxonomy; optionally runs the
    multi-seed sweep; writes the results JSON to ``results_path``; and renders
    the markdown report via :func:`tiny_llm.phase5_report.build_report` when
    ``render_report`` is true. Returns the assembled results dict.
    """
    device = resolve_device(str(device))
    tokenizer = BPETokenizer.load(tokenizer_path)
    base_model, _ = load_model(checkpoint, device)
    dtype_name = "float32"
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        base_model = base_model.to(dtype=torch.bfloat16)
        dtype_name = "bfloat16"
    base_model.eval()
    params = sum(param.numel() for param in base_model.parameters())
    block_size = int(base_model.cfg.block_size)

    lora_path = Path(lora_adapter)
    if lora_path.exists():
        lora_model = copy.deepcopy(base_model)
        adapter_payload = torch.load(
            lora_path, map_location="cpu", weights_only=True
        )
        adapter_cfg = adapter_payload["config"]
        apply_lora(
            lora_model,
            r=adapter_cfg["r"],
            alpha=adapter_cfg["alpha"],
            dropout=adapter_cfg["dropout"],
            target_modules=tuple(adapter_cfg["target_modules"]),
        )
        load_lora(lora_model, lora_path)
        lora_model.eval()
        model_kind = "lora"
        trainable_params = count_trainable_params(lora_model)
    else:
        lora_model = base_model
        model_kind = "base"
        trainable_params = 0

    cleaned_dir = Path(cleaned_dir)
    train_text = (cleaned_dir / "train.txt").read_text(encoding="utf-8")
    val_text = (cleaned_dir / "val.txt").read_text(encoding="utf-8")
    task = build_name_task(
        train_text, val_text, tokenizer, block_size=block_size, seed=seed
    )
    eos_id = tokenizer.special_to_id.get("<|endoftext|>")
    name_eval = evaluate_name_task(
        lora_model,
        tokenizer,
        task["eval"],
        device,
        block_size=block_size,
        max_new_tokens=8,
        eos_id=eos_id,
    )
    baseline_eval = evaluate_name_task(
        base_model,
        tokenizer,
        task["eval"],
        device,
        block_size=block_size,
        max_new_tokens=8,
        eos_id=eos_id,
    )
    task_cal = task_calibration(
        lora_model,
        tokenizer,
        task["eval"],
        device,
        block_size=block_size,
        max_new_tokens=8,
        n_bins=n_bins,
    )
    for record, cal_record in zip(
        name_eval["records"], task_cal.get("records") or []
    ):
        record["confidence"] = cal_record["confidence"]

    perplexity = evaluate_perplexity(
        base_model, data_dir, device, max_batches=max_batches, seed=seed
    )

    prompts = load_prompts_from_text(
        cleaned_dir / "val.txt", n_prompts=generation_prompts, seed=seed
    )
    if not prompts:
        raise ValueError(
            "no generation prompts could be loaded from "
            f"{cleaned_dir / 'val.txt'}"
        )
    sampling_seeds = [int(value) for value in generation_seeds]
    if not sampling_seeds:
        raise ValueError("generation_seeds must not be empty")
    all_records: list[dict] = []
    for sampling_seed in sampling_seeds:
        all_records.extend(
            evaluate_generation(
                base_model,
                tokenizer,
                prompts,
                device,
                max_new_tokens=generation_tokens,
                seed=sampling_seed,
            )
        )
    judge = make_judge(judge_backend)
    judged = judge_responses(judge, all_records)
    scores = [float(record["judge"]["score"]) for record in judged]
    judge_score = {
        "mean": sum(scores) / len(scores),
        "ci": bootstrap_ci(scores, seed=seed),
    }
    generation = {
        "n_prompts": len(prompts),
        "sampling_seeds": sampling_seeds,
        "max_new_tokens": int(generation_tokens),
        "temperature": 0.8,
        "top_k": 50,
        "top_p": 0.95,
        "records": judged,
        "judge_score": judge_score,
        "dimension_means": _dimension_means(judged),
    }
    judge_info = _judge_info(judge, judge_backend, len(judged))

    next_token = next_token_calibration(
        base_model,
        data_dir,
        device,
        max_batches=min(max_batches, 20),
        n_bins=n_bins,
        seed=seed,
    )
    calibration = {"next_token": next_token, "task": task_cal}

    failures = build_failure_taxonomy(
        name_eval["records"], judged, max_examples=3
    )

    if skip_seed_sweep:
        seed_sweep: dict = {}
    else:
        seed_sweep = run_seed_sweep(
            seeds=tuple(int(value) for value in train_seeds),
            data_dir=str(data_dir),
            cleaned_dir=str(cleaned_dir),
            tokenizer_path=str(tokenizer_path),
            out_dir=DEFAULT_SEED_SWEEP_DIR,
            max_steps=seed_steps,
            device=str(device),
            force_train=force_train,
            max_batches=max_batches,
            n_bins=n_bins,
            generation_prompts=8,
            judge_backend=judge_backend,
        )

    config = {
        "checkpoint": str(checkpoint),
        "tokenizer": str(tokenizer_path),
        "data_dir": str(data_dir),
        "cleaned_dir": str(cleaned_dir),
        "lora_adapter": str(lora_adapter),
        "device": str(device),
        "dtype": dtype_name,
        "seed": int(seed),
        "params": int(params),
        "block_size": block_size,
        "reproduce": _reproduce_command(
            checkpoint=checkpoint,
            tokenizer_path=tokenizer_path,
            data_dir=data_dir,
            cleaned_dir=cleaned_dir,
            lora_adapter=lora_adapter,
            results_path=results_path,
            report_path=report_path,
            chart_dir=chart_dir,
            device=device,
            seed=seed,
            max_batches=max_batches,
            n_bins=n_bins,
            judge_backend=judge_backend,
            generation_prompts=generation_prompts,
            generation_seeds=sampling_seeds,
            generation_tokens=generation_tokens,
            train_seeds=train_seeds,
            seed_steps=seed_steps,
            skip_seed_sweep=skip_seed_sweep,
            force_train=force_train,
            render_report=render_report,
        ),
    }
    majority_baseline = task["stats"]["majority_baseline_accuracy"]
    results = {
        "config": config,
        "perplexity": perplexity,
        "name_task": {
            "task": {
                "name": "name_extraction",
                "question": task["question"],
                "n_train": task["stats"]["n_train"],
                "n_eval": task["stats"]["n_eval"],
                "majority_baseline_accuracy": majority_baseline,
                "unique_eval_names": task["stats"]["unique_eval_names"],
            },
            "model": {
                "kind": model_kind,
                "adapter": str(lora_adapter) if model_kind == "lora" else None,
                "trainable_params": int(trainable_params),
            },
            "accuracy": name_eval["accuracy"],
            "accuracy_ci": name_eval["accuracy_ci"],
            "target_loss": name_eval["target_loss"],
            "target_perplexity": name_eval["target_perplexity"],
            "n_examples": name_eval["n_examples"],
            "n_correct": name_eval["n_correct"],
            "majority_baseline_accuracy": majority_baseline,
            "baseline_accuracy": baseline_eval["accuracy"],
            "records": name_eval["records"],
        },
        "generation": generation,
        "judge": judge_info,
        "calibration": calibration,
        "failures": failures,
        "seed_sweep": seed_sweep,
    }

    results_path = Path(results_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    if render_report:
        build_report(results_path, out_path=report_path, chart_dir=chart_dir)
    return results


def _fmt_seed_metric(metric: str, value) -> str:
    if metric == "accuracy":
        return f"{float(value) * 100:.1f}%"
    if metric == "perplexity":
        return f"{float(value):.2f}"
    return f"{float(value):.3f}"


def _print_summary(
    results: dict,
    results_path,
    report_path,
    render_report: bool,
) -> None:
    perplexity = results["perplexity"]
    ppl_ci = perplexity.get("ci") or {}
    if ppl_ci.get("low") is not None and ppl_ci.get("high") is not None:
        ppl_text = (
            f"{perplexity['perplexity']:.2f} (95% CI "
            f"{math.exp(ppl_ci['low']):.2f}-"
            f"{math.exp(ppl_ci['high']):.2f})"
        )
    else:
        ppl_text = f"{perplexity['perplexity']:.2f}"
    print(f"Perplexity: {ppl_text}")

    name_task = results["name_task"]
    acc_ci = name_task.get("accuracy_ci") or {}
    if acc_ci.get("low") is not None and acc_ci.get("high") is not None:
        acc_text = (
            f"{name_task['accuracy'] * 100:.1f}% (95% CI "
            f"{acc_ci['low'] * 100:.1f}%-{acc_ci['high'] * 100:.1f}%)"
        )
    else:
        acc_text = f"{name_task['accuracy'] * 100:.1f}%"
    print(
        f"Name accuracy: {acc_text} "
        f"(baseline {name_task['baseline_accuracy'] * 100:.1f}%, "
        f"majority {name_task['majority_baseline_accuracy'] * 100:.1f}%)"
    )

    generation = results["generation"]
    judge_score = generation["judge_score"]
    judge_ci = judge_score.get("ci") or {}
    judge_text = f"{judge_score['mean']:.2f}/5.00"
    if judge_ci.get("low") is not None and judge_ci.get("high") is not None:
        judge_text += (
            f" (95% CI {judge_ci['low']:.2f}-{judge_ci['high']:.2f})"
        )
    print(
        f"Judge score: {judge_text} "
        f"[backend: {results['judge']['backend']}]"
    )

    next_token = results["calibration"]["next_token"]
    task_cal = results["calibration"]["task"]
    print(
        f"Calibration: next-token ECE {next_token['ece']:.3f}, "
        f"task ECE {task_cal['ece']:.3f}"
    )

    combined = (results.get("failures") or {}).get("combined") or {}
    categories = combined.get("categories") or []
    if categories:
        top = ", ".join(
            f"{category['name']} ({category['count']})"
            for category in categories[:3]
        )
    else:
        top = "none"
    print(f"Top failure categories: {top}")

    seed_sweep = results.get("seed_sweep") or {}
    summary = seed_sweep.get("summary") or {}
    if summary:
        parts = []
        for metric, label in (
            ("perplexity", "perplexity"),
            ("accuracy", "accuracy"),
            ("ece", "ECE"),
            ("judge_score", "judge score"),
        ):
            row = summary.get(metric) or {}
            if "mean" not in row:
                continue
            mean_text = _fmt_seed_metric(metric, row["mean"])
            if "std" in row:
                std_text = _fmt_seed_metric(metric, row["std"])
                parts.append(f"{label} {mean_text} +/- {std_text}")
            else:
                parts.append(f"{label} {mean_text}")
        n_seeds = len(
            seed_sweep.get("seeds") or seed_sweep.get("per_seed") or []
        )
        print(f"Seed sweep ({n_seeds} seeds): " + ", ".join(parts))
    else:
        print("Seed sweep: skipped")

    print(f"Results: {results_path}")
    if render_report:
        print(f"Report: {report_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Phase 5 evaluation suite and render the report."
    )
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--cleaned-dir", default=DEFAULT_CLEANED_DIR)
    parser.add_argument("--lora-adapter", default=DEFAULT_LORA_ADAPTER)
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--report", default=DEFAULT_REPORT)
    parser.add_argument("--chart-dir", default=DEFAULT_CHART_DIR)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--max-batches", type=int, default=50)
    parser.add_argument("--n-bins", type=int, default=10)
    parser.add_argument("--judge-backend", default="rubric")
    parser.add_argument("--generation-prompts", type=int, default=16)
    parser.add_argument(
        "--generation-seeds",
        default="1337,1338,1339",
        help="comma-separated sampling seeds (default: 1337,1338,1339)",
    )
    parser.add_argument("--generation-tokens", type=int, default=48)
    parser.add_argument(
        "--train-seeds",
        default="1337,1338,1339",
        help="comma-separated training seeds for the seed sweep "
        "(default: 1337,1338,1339)",
    )
    parser.add_argument("--seed-steps", type=int, default=3000)
    parser.add_argument(
        "--skip-seed-sweep",
        action="store_true",
        help="skip training and evaluating the multi-seed checkpoints",
    )
    parser.add_argument(
        "--force-train",
        action="store_true",
        help="retrain seed-sweep checkpoints even when they already exist",
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="write the JSON results without rendering the markdown report",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        generation_seeds = _parse_seed_list(args.generation_seeds)
        train_seeds = _parse_seed_list(args.train_seeds)
        results = run_eval_suite(
            checkpoint=args.checkpoint,
            tokenizer_path=args.tokenizer,
            data_dir=args.data_dir,
            cleaned_dir=args.cleaned_dir,
            lora_adapter=args.lora_adapter,
            results_path=args.results,
            report_path=args.report,
            chart_dir=args.chart_dir,
            device=args.device,
            seed=args.seed,
            max_batches=args.max_batches,
            n_bins=args.n_bins,
            judge_backend=args.judge_backend,
            generation_prompts=args.generation_prompts,
            generation_seeds=generation_seeds,
            generation_tokens=args.generation_tokens,
            train_seeds=train_seeds,
            seed_steps=args.seed_steps,
            skip_seed_sweep=args.skip_seed_sweep,
            force_train=args.force_train,
            render_report=not args.no_report,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    _print_summary(
        results,
        args.results,
        args.report,
        render_report=not args.no_report,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
