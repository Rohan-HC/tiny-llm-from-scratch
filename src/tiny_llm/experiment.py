"""Controlled raw-vs-cleaned training experiment for Phase 2."""

from __future__ import annotations

import argparse
import csv
import filecmp
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .config import Config, load_config
from .data import BinaryDataset
from .generate import load_model
from .tokenizer import BPETokenizer
from .train import resolve_amp_dtype, train
from .utils import resolve_device, set_seed

CLEANED_FILES = {
    "raw": "train_raw.txt",
    "clean": "train.txt",
    "val": "val.txt",
}


def _read_cleaned_texts(cleaned_dir: Path) -> dict[str, str]:
    texts: dict[str, str] = {}
    for key, filename in CLEANED_FILES.items():
        path = cleaned_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"cleaned data file not found: {path}; "
                "run `python -m tiny_llm.clean` first"
            )
        texts[key] = path.read_text(encoding="utf-8")
    return texts


def _load_effective_config(
    config_path: str | Path,
    max_steps: int | None = None,
    device: str | None = None,
    seed: int | None = None,
) -> Config:
    cfg = load_config(config_path)
    if max_steps is not None:
        cfg.train.max_steps = int(max_steps)
    if device is not None:
        cfg.train.device = str(device)
    if seed is not None:
        cfg.train.seed = int(seed)
    return cfg


def _write_split(
    split_dir: Path,
    train_ids: list[int],
    val_ids: list[int],
    train_text: str,
    tokenizer: BPETokenizer,
) -> dict:
    split_dir.mkdir(parents=True, exist_ok=True)
    np.asarray(train_ids, dtype=np.uint16).tofile(split_dir / "train.bin")
    np.asarray(val_ids, dtype=np.uint16).tofile(split_dir / "val.bin")
    tokenizer.save(split_dir / "tokenizer.json")
    chars_per_token = len(train_text) / len(train_ids) if train_ids else 0.0
    meta = {
        "vocab_size": tokenizer.vocab_size,
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "chars": len(train_text),
        "chars_per_token": chars_per_token,
    }
    (split_dir / "meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return meta


def _read_eval_curve(log_path: Path) -> list[dict]:
    curve: list[dict] = []
    with log_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            curve.append(
                {
                    "step": int(row["step"]),
                    "train_loss": float(row["train_loss"]),
                    "val_loss": float(row["val_loss"]),
                }
            )
    return curve


def _evaluate_checkpoint(
    checkpoint_path: Path,
    val_path: Path,
    block_size: int,
    batch_size: int,
    eval_batches: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
) -> float:
    model, _ = load_model(checkpoint_path, device)
    model.eval()
    dataset = BinaryDataset(val_path, block_size, device=device)
    generator = torch.Generator().manual_seed(seed)
    use_amp = amp_dtype != torch.float32
    total = 0.0
    with torch.no_grad():
        for _ in range(eval_batches):
            x, y = dataset.get_batch(batch_size, generator=generator)
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                _, loss = model(x, y)
            total += float(loss.item())
    return total / eval_batches


def run_experiment(
    config_path="configs/tiny.toml",
    cleaned_dir="data/cleaned",
    work_dir="data/phase2",
    out_dir="checkpoints/phase2",
    results_path="reports/phase2_results.json",
    max_steps=None,
    device=None,
    eval_batches=50,
    seed=None,
) -> dict:
    """Train raw and cleaned models with identical compute and compare them."""
    cleaned_dir = Path(cleaned_dir)
    work_dir = Path(work_dir)
    out_dir = Path(out_dir)
    results_path = Path(results_path)
    eval_batches = int(eval_batches)
    if eval_batches < 1:
        raise ValueError(f"eval_batches must be >= 1, got {eval_batches}")

    texts = _read_cleaned_texts(cleaned_dir)
    raw_train_text = texts["raw"]
    clean_train_text = texts["clean"]
    val_text = texts["val"]

    base_cfg = _load_effective_config(
        config_path, max_steps=max_steps, device=device, seed=seed
    )
    if base_cfg.model.vocab_size > 65536:
        raise ValueError(
            "vocab_size must be <= 65536 to fit in uint16 token files, "
            f"got {base_cfg.model.vocab_size}"
        )

    work_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = BPETokenizer.train(
        raw_train_text, vocab_size=base_cfg.model.vocab_size
    )
    tokenizer.save(work_dir / "tokenizer.json")
    base_cfg.model.vocab_size = tokenizer.vocab_size

    raw_ids = tokenizer.encode(raw_train_text)
    clean_ids = tokenizer.encode(clean_train_text)
    val_ids = tokenizer.encode(val_text)

    split_ids = {"raw": raw_ids, "clean": clean_ids}
    split_texts = {"raw": raw_train_text, "clean": clean_train_text}
    metas: dict[str, dict] = {}
    for name in ("raw", "clean"):
        metas[name] = _write_split(
            work_dir / name,
            split_ids[name],
            val_ids,
            split_texts[name],
            tokenizer,
        )

    runs: dict[str, dict] = {}
    run_cfgs: dict[str, Config] = {}
    for name in ("raw", "clean"):
        cfg = _load_effective_config(
            config_path, max_steps=max_steps, device=device, seed=seed
        )
        cfg.train.data_dir = str(work_dir / name)
        cfg.train.out_dir = str(out_dir / name)
        train_result = train(cfg)
        run_cfgs[name] = cfg

        eval_curve = _read_eval_curve(Path(cfg.train.out_dir) / "log.csv")
        run_device = resolve_device(cfg.train.device)
        amp_dtype = resolve_amp_dtype(cfg.train.dtype, run_device)
        set_seed(cfg.train.seed)
        final_val_loss = _evaluate_checkpoint(
            Path(cfg.train.out_dir) / "best.pt",
            work_dir / name / "val.bin",
            cfg.model.block_size,
            cfg.train.batch_size,
            eval_batches,
            run_device,
            amp_dtype,
            cfg.train.seed + 1,
        )
        runs[name] = {
            "data_dir": cfg.train.data_dir,
            "out_dir": cfg.train.out_dir,
            "train_tokens": metas[name]["train_tokens"],
            "val_tokens": metas[name]["val_tokens"],
            "train_chars": metas[name]["chars"],
            "best_val_loss": float(train_result["best_val_loss"]),
            "best_step": int(train_result["best_step"]),
            "final_val_loss": final_val_loss,
            "final_val_perplexity": math.exp(final_val_loss),
            "eval_curve": eval_curve,
            "elapsed_s": float(train_result["elapsed_s"]),
        }

    raw_run = runs["raw"]
    clean_run = runs["clean"]
    val_loss_delta = raw_run["final_val_loss"] - clean_run["final_val_loss"]
    val_loss_delta_pct = 100.0 * val_loss_delta / raw_run["final_val_loss"]
    perplexity_ratio = (
        raw_run["final_val_perplexity"] / clean_run["final_val_perplexity"]
    )
    tokens_seen = (
        base_cfg.train.max_steps
        * base_cfg.train.batch_size
        * base_cfg.train.grad_accum_steps
        * base_cfg.model.block_size
    )
    eval_tokens = (
        eval_batches * base_cfg.train.batch_size * base_cfg.model.block_size
    )
    same_val_set = filecmp.cmp(
        work_dir / "raw" / "val.bin",
        work_dir / "clean" / "val.bin",
        shallow=False,
    )
    same_seed = run_cfgs["raw"].train.seed == run_cfgs["clean"].train.seed
    same_steps = (
        run_cfgs["raw"].train.max_steps == run_cfgs["clean"].train.max_steps
        and run_cfgs["raw"].train.batch_size
        == run_cfgs["clean"].train.batch_size
        and run_cfgs["raw"].train.grad_accum_steps
        == run_cfgs["clean"].train.grad_accum_steps
        and run_cfgs["raw"].model.block_size
        == run_cfgs["clean"].model.block_size
    )

    raw_chars_per_token = len(raw_train_text) / len(raw_ids) if raw_ids else 0.0
    clean_chars_per_token = (
        len(clean_train_text) / len(clean_ids) if clean_ids else 0.0
    )
    raw_bytes_per_token = (
        len(raw_train_text.encode("utf-8")) / len(raw_ids) if raw_ids else 0.0
    )
    clean_bytes_per_token = (
        len(clean_train_text.encode("utf-8")) / len(clean_ids)
        if clean_ids
        else 0.0
    )

    results = {
        "config": {
            "config_path": str(config_path),
            "model": asdict(base_cfg.model),
            "train": asdict(base_cfg.train),
        },
        "tokenizer": {
            "vocab_size": tokenizer.vocab_size,
            "raw_chars_per_token": raw_chars_per_token,
            "clean_chars_per_token": clean_chars_per_token,
            "raw_bytes_per_token": raw_bytes_per_token,
            "clean_bytes_per_token": clean_bytes_per_token,
        },
        "runs": runs,
        "comparison": {
            "delta_definition": (
                "raw - clean; positive means cleaned data gave lower val loss"
            ),
            "val_loss_delta": val_loss_delta,
            "val_loss_delta_pct": val_loss_delta_pct,
            "perplexity_ratio": perplexity_ratio,
            "tokens_seen": tokens_seen,
            "eval_batches": eval_batches,
            "eval_tokens": eval_tokens,
            "same_val_set": bool(same_val_set),
            "same_seed": bool(same_seed),
            "same_steps": bool(same_steps),
        },
    }

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    _print_summary(results, results_path)
    return results


def _print_summary(results: dict, results_path: Path) -> None:
    runs = results["runs"]
    comparison = results["comparison"]
    print("Phase 2 raw-vs-clean experiment")
    print(
        f"{'run':<6} {'train_tokens':>12} {'best_val_loss':>14} "
        f"{'final_val_loss':>15} {'perplexity':>11} {'elapsed_s':>10}"
    )
    for name in ("raw", "clean"):
        run = runs[name]
        print(
            f"{name:<6} {run['train_tokens']:>12,} "
            f"{run['best_val_loss']:>14.4f} "
            f"{run['final_val_loss']:>15.4f} "
            f"{run['final_val_perplexity']:>11.3f} "
            f"{run['elapsed_s']:>10.2f}"
        )
    print(
        f"delta (raw - clean): val_loss={comparison['val_loss_delta']:+.4f} "
        f"({comparison['val_loss_delta_pct']:+.2f}%), "
        f"perplexity_ratio={comparison['perplexity_ratio']:.4f}"
    )
    print(f"results: {results_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Phase 2 raw-vs-cleaned controlled experiment."
    )
    parser.add_argument(
        "--config", default="configs/tiny.toml", help="path to TOML config"
    )
    parser.add_argument(
        "--cleaned-dir",
        default="data/cleaned",
        help="directory containing train_raw.txt, train.txt, val.txt",
    )
    parser.add_argument(
        "--work-dir",
        default="data/phase2",
        help="directory for tokenized raw/clean datasets",
    )
    parser.add_argument(
        "--out-dir",
        default="checkpoints/phase2",
        help="directory for raw/clean checkpoints",
    )
    parser.add_argument(
        "--results",
        default="reports/phase2_results.json",
        help="path to write the results JSON",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="override [train].max_steps",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="override [train].device (auto, cpu, cuda, mps)",
    )
    parser.add_argument(
        "--eval-batches",
        type=int,
        default=50,
        help="number of batches for final validation evaluation",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="override [train].seed"
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_experiment(
            config_path=args.config,
            cleaned_dir=args.cleaned_dir,
            work_dir=args.work_dir,
            out_dir=args.out_dir,
            results_path=args.results,
            max_steps=args.max_steps,
            device=args.device,
            eval_batches=args.eval_batches,
            seed=args.seed,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
