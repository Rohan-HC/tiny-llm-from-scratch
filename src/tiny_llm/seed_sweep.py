"""Multi-seed training sweep and across-seed confidence intervals for Phase 5.

Each seed trains an otherwise identical model (same config, data, and step
budget) into ``<out_dir>/seed_<seed>/best.pt`` and is evaluated on validation
perplexity, next-token calibration (ECE), and judged story continuations. The
across-seed summary reports the mean, sample standard deviation, and a
two-sided Student-t confidence interval for each metric.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path

import torch

from . import train as train_module
from .calibration import next_token_calibration
from .config import load_config
from .evals import (
    evaluate_generation,
    evaluate_perplexity,
    load_prompts_from_text,
)
from .generate import load_model
from .judge import judge_responses, make_judge
from .tokenizer import BPETokenizer
from .utils import resolve_device

__all__ = [
    "mean_ci",
    "train_seed_model",
    "evaluate_seed",
    "run_seed_sweep",
    "main",
]

# Two-sided Student-t critical values for df = 1..30.
_T_CRITICAL: dict[float, dict[int, float]] = {
    0.90: {
        1: 6.314,
        2: 2.920,
        3: 2.353,
        4: 2.132,
        5: 2.015,
        6: 1.943,
        7: 1.895,
        8: 1.860,
        9: 1.833,
        10: 1.812,
        11: 1.796,
        12: 1.782,
        13: 1.771,
        14: 1.761,
        15: 1.753,
        16: 1.746,
        17: 1.740,
        18: 1.734,
        19: 1.729,
        20: 1.725,
        21: 1.721,
        22: 1.717,
        23: 1.714,
        24: 1.711,
        25: 1.708,
        26: 1.706,
        27: 1.703,
        28: 1.701,
        29: 1.699,
        30: 1.697,
    },
    0.95: {
        1: 12.706,
        2: 4.303,
        3: 3.182,
        4: 2.776,
        5: 2.571,
        6: 2.447,
        7: 2.365,
        8: 2.306,
        9: 2.262,
        10: 2.228,
        11: 2.201,
        12: 2.179,
        13: 2.160,
        14: 2.145,
        15: 2.131,
        16: 2.120,
        17: 2.110,
        18: 2.101,
        19: 2.093,
        20: 2.086,
        21: 2.080,
        22: 2.074,
        23: 2.069,
        24: 2.064,
        25: 2.060,
        26: 2.056,
        27: 2.052,
        28: 2.048,
        29: 2.045,
        30: 2.042,
    },
    0.99: {
        1: 63.657,
        2: 9.925,
        3: 5.841,
        4: 4.604,
        5: 4.032,
        6: 3.707,
        7: 3.499,
        8: 3.355,
        9: 3.250,
        10: 3.169,
        11: 3.106,
        12: 3.055,
        13: 3.012,
        14: 2.977,
        15: 2.947,
        16: 2.921,
        17: 2.898,
        18: 2.878,
        19: 2.861,
        20: 2.845,
        21: 2.831,
        22: 2.819,
        23: 2.807,
        24: 2.797,
        25: 2.787,
        26: 2.779,
        27: 2.771,
        28: 2.763,
        29: 2.756,
        30: 2.750,
    },
}

# Normal-approximation critical values used when df = n - 1 > 30.
_Z_CRITICAL: dict[float, float] = {
    0.90: 1.645,
    0.95: 1.96,
    0.99: 2.576,
}


def mean_ci(values: Sequence[float], confidence: float = 0.95) -> dict:
    """Mean, sample standard deviation, and Student-t CI for ``values``.

    ``std`` uses ``ddof=1``; a single value has ``std=0`` and
    ``ci_low == ci_high == mean``. For ``n >= 2`` the interval is
    ``mean +/- t * std / sqrt(n)`` where ``t`` is the two-sided critical value
    for ``df = n - 1``. Supported confidence levels are 0.90, 0.95, and 0.99:
    the t table covers df 1..30 and df > 30 falls back to the normal
    approximation (1.645, 1.96, and 2.576 respectively). Empty, non-numeric,
    or non-finite values and unsupported confidence levels raise ValueError.
    """
    if isinstance(values, (str, bytes)):
        raise ValueError("values must be a sequence of numbers")
    try:
        samples = [float(value) for value in values]
    except (TypeError, ValueError) as exc:
        raise ValueError("values must be a sequence of numbers") from exc
    if not samples:
        raise ValueError("values must not be empty")
    if any(not math.isfinite(value) for value in samples):
        raise ValueError("values must be finite numbers")
    if confidence not in _T_CRITICAL:
        supported = ", ".join(f"{level:g}" for level in sorted(_T_CRITICAL))
        raise ValueError(
            f"confidence must be one of {supported}, got {confidence!r}"
        )

    n = len(samples)
    mean = sum(samples) / n
    if n == 1:
        std = 0.0
        half_width = 0.0
    else:
        variance = sum((value - mean) ** 2 for value in samples) / (n - 1)
        std = math.sqrt(variance)
        df = n - 1
        if df <= 30:
            critical = _T_CRITICAL[confidence][df]
        else:
            critical = _Z_CRITICAL[confidence]
        half_width = critical * std / math.sqrt(n)
    return {
        "mean": float(mean),
        "std": float(std),
        "ci_low": float(mean - half_width),
        "ci_high": float(mean + half_width),
        "n": int(n),
    }


def train_seed_model(
    seed,
    data_dir="data/phase2/clean",
    out_dir="checkpoints/phase5",
    max_steps=3000,
    config_path="configs/tiny.toml",
    device="auto",
    eval_interval=500,
    log_interval=500,
    force=False,
) -> Path:
    """Train (or reuse) the Phase 5 model for one random seed.

    The target checkpoint is ``<out_dir>/seed_<seed>/best.pt``. When it
    already exists and ``force`` is false it is returned without loading the
    config or training. Otherwise the config at ``config_path`` is loaded,
    its ``[train]`` fields are overridden with the sweep settings, and
    :func:`tiny_llm.train.train` is called. Raises FileNotFoundError when
    training does not produce ``best.pt``.
    """
    seed = int(seed)
    run_dir = Path(out_dir) / f"seed_{seed}"
    best_path = run_dir / "best.pt"
    if best_path.exists() and not force:
        return best_path

    cfg = load_config(config_path)
    cfg.train.data_dir = str(data_dir)
    cfg.train.out_dir = str(run_dir)
    cfg.train.max_steps = int(max_steps)
    cfg.train.seed = seed
    cfg.train.device = str(device)
    cfg.train.eval_interval = int(eval_interval)
    cfg.train.log_interval = int(log_interval)
    train_module.train(cfg)
    if not best_path.exists():
        raise FileNotFoundError(
            f"training did not produce a checkpoint at {best_path}"
        )
    return best_path


def evaluate_seed(
    checkpoint,
    tokenizer,
    data_dir,
    cleaned_dir,
    device,
    seed,
    max_batches=50,
    n_bins=10,
    generation_prompts=8,
    generation_seed=1337,
    judge=None,
) -> dict:
    """Evaluate one seed's checkpoint on perplexity, calibration, and generation.

    The model is loaded from ``checkpoint``, cast to bfloat16 on CUDA when
    supported (float32 otherwise), and set to eval mode. Perplexity and
    next-token calibration are measured on ``<data_dir>/val.bin`` with
    ``seed``; calibration uses at most ``min(max_batches, 20)`` batches.
    Writing prompts are drawn from ``<cleaned_dir>/val.txt`` with
    ``generation_seed``, continuations are sampled with ``max_new_tokens=48``,
    and each continuation is scored by ``judge`` (a deterministic rubric judge
    when omitted). ``judge_score`` is the mean judge score over the sampled
    continuations, or 0.0 when no prompts were available.
    """
    seed = int(seed)
    if isinstance(device, str):
        device = resolve_device(device)
    else:
        device = torch.device(device)

    model, _ = load_model(checkpoint, device)
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        model = model.to(dtype=torch.bfloat16)
    else:
        model = model.to(dtype=torch.float32)
    model.eval()

    perplexity = evaluate_perplexity(
        model, data_dir, device, max_batches=max_batches, seed=seed
    )
    calibration = next_token_calibration(
        model,
        data_dir,
        device,
        max_batches=min(max_batches, 20),
        n_bins=n_bins,
        seed=seed,
    )

    prompts = load_prompts_from_text(
        Path(cleaned_dir) / "val.txt",
        n_prompts=generation_prompts,
        seed=generation_seed,
    )
    records = evaluate_generation(
        model,
        tokenizer,
        prompts,
        device,
        max_new_tokens=48,
        seed=generation_seed,
    )
    active_judge = judge if judge is not None else make_judge("rubric")
    judged = judge_responses(active_judge, records)
    if judged:
        judge_score = sum(
            float(record["judge"]["score"]) for record in judged
        ) / len(judged)
    else:
        judge_score = 0.0

    loss = float(perplexity["loss"])
    return {
        "seed": seed,
        "checkpoint": str(checkpoint),
        "perplexity": float(math.exp(loss)),
        "loss": loss,
        "ece": float(calibration["ece"]),
        "judge_score": float(judge_score),
        "n_tokens": int(perplexity["n_tokens"]),
        "judge_backend": str(getattr(active_judge, "backend", "unknown")),
    }


def run_seed_sweep(
    seeds=(1337, 1338, 1339),
    data_dir="data/phase2/clean",
    cleaned_dir="data/cleaned",
    tokenizer_path="data/phase2/tokenizer.json",
    out_dir="checkpoints/phase5",
    max_steps=3000,
    device="auto",
    force_train=False,
    max_batches=50,
    n_bins=10,
    generation_prompts=8,
    judge_backend="rubric",
) -> dict:
    """Train and evaluate one model per seed and summarize across seeds.

    The device is resolved once, the tokenizer is loaded once, and a single
    judge is created and reused for every seed. Each seed's checkpoint is
    produced by :func:`train_seed_model` (reused when it already exists unless
    ``force_train`` is true) and scored by :func:`evaluate_seed`. The summary
    reports :func:`mean_ci` across seeds for perplexity, ECE, and judge score.
    Raises ValueError when ``seeds`` is empty.
    """
    seed_list = [int(seed) for seed in seeds]
    if not seed_list:
        raise ValueError("seeds must not be empty")

    resolved_device = resolve_device(device)
    tokenizer = BPETokenizer.load(tokenizer_path)
    judge = make_judge(judge_backend)

    rows: list[dict] = []
    for seed in seed_list:
        checkpoint = train_seed_model(
            seed,
            data_dir=data_dir,
            out_dir=out_dir,
            max_steps=max_steps,
            device=str(resolved_device),
            force=force_train,
        )
        row = evaluate_seed(
            checkpoint,
            tokenizer,
            data_dir,
            cleaned_dir,
            resolved_device,
            seed,
            max_batches=max_batches,
            n_bins=n_bins,
            generation_prompts=generation_prompts,
            judge=judge,
        )
        rows.append(row)

    return {
        "seeds": seed_list,
        "max_steps": int(max_steps),
        "per_seed": rows,
        "summary": {
            "perplexity": mean_ci([row["perplexity"] for row in rows]),
            "ece": mean_ci([row["ece"] for row in rows]),
            "judge_score": mean_ci([row["judge_score"] for row in rows]),
        },
    }


def _parse_seeds(text: str) -> list[int]:
    parts = [part.strip() for part in str(text).split(",")]
    parts = [part for part in parts if part]
    if not parts:
        raise ValueError("seeds must not be empty")
    try:
        return [int(part) for part in parts]
    except ValueError as exc:
        raise ValueError(f"invalid seed list: {text!r}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate one Phase 5 model per random seed."
    )
    parser.add_argument(
        "--seeds",
        type=_parse_seeds,
        default="1337,1338,1339",
        help="comma-separated list of training seeds",
    )
    parser.add_argument(
        "--data-dir",
        default="data/phase2/clean",
        help="directory containing train.bin, val.bin, and meta.json",
    )
    parser.add_argument(
        "--cleaned-dir",
        default="data/cleaned",
        help="directory containing val.txt for generation prompts",
    )
    parser.add_argument(
        "--tokenizer",
        default="data/phase2/tokenizer.json",
        help="path to the tokenizer JSON",
    )
    parser.add_argument(
        "--out-dir",
        default="checkpoints/phase5",
        help="directory for seed_<seed>/ checkpoints",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=3000,
        help="training steps per seed",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="device to train and evaluate on (auto, cpu, cuda, mps)",
    )
    parser.add_argument(
        "--force-train",
        action="store_true",
        help="retrain even when seed_<seed>/best.pt already exists",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=50,
        help="validation batches for perplexity evaluation",
    )
    parser.add_argument(
        "--n-bins",
        type=int,
        default=10,
        help="number of calibration bins",
    )
    parser.add_argument(
        "--generation-prompts",
        type=int,
        default=8,
        help="number of writing prompts to sample per seed",
    )
    parser.add_argument(
        "--judge-backend",
        default="rubric",
        help="judge backend (rubric, anthropic, openai, auto)",
    )
    parser.add_argument(
        "--results",
        default=None,
        help="optional path to write the sweep results JSON",
    )
    return parser


def _print_summary(results: dict, results_path: Path | None) -> None:
    print(
        f"Seed sweep: {len(results['seeds'])} seed(s), "
        f"max_steps={results['max_steps']}"
    )
    print(
        f"{'seed':>6} {'perplexity':>11} {'loss':>8} {'ece':>7} "
        f"{'judge':>7} {'n_tokens':>9}  checkpoint"
    )
    for row in results["per_seed"]:
        print(
            f"{row['seed']:>6} {row['perplexity']:>11.3f} "
            f"{row['loss']:>8.4f} {row['ece']:>7.4f} "
            f"{row['judge_score']:>7.2f} {row['n_tokens']:>9,}  "
            f"{row['checkpoint']}"
        )
    for metric in ("perplexity", "ece", "judge_score"):
        stats = results["summary"][metric]
        print(
            f"{metric}: mean={stats['mean']:.4f} std={stats['std']:.4f} "
            f"95% CI [{stats['ci_low']:.4f}, {stats['ci_high']:.4f}] "
            f"(n={stats['n']})"
        )
    if results_path is not None:
        print(f"results: {results_path}")


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        results = run_seed_sweep(
            seeds=args.seeds,
            data_dir=args.data_dir,
            cleaned_dir=args.cleaned_dir,
            tokenizer_path=args.tokenizer,
            out_dir=args.out_dir,
            max_steps=args.max_steps,
            device=args.device,
            force_train=args.force_train,
            max_batches=args.max_batches,
            n_bins=args.n_bins,
            generation_prompts=args.generation_prompts,
            judge_backend=args.judge_backend,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None

    results_path = Path(args.results) if args.results else None
    if results_path is not None:
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_path.write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf-8"
        )
    _print_summary(results, results_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
