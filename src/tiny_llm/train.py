"""Train a tiny GPT language model on a prepared binary token dataset."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

from .config import Config, load_config
from .data import BinaryDataset
from .model import GPT
from .utils import resolve_device, set_seed


def get_lr(step: int, cfg: Config) -> float:
    """Learning rate for 0-based optimizer step ``step``: warmup then cosine decay."""
    t = cfg.train
    if t.warmup_steps > 0 and step < t.warmup_steps:
        return t.learning_rate * (step + 1) / t.warmup_steps
    if t.max_steps <= t.warmup_steps:
        return t.min_lr
    progress = (step - t.warmup_steps) / max(1, t.max_steps - t.warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return t.min_lr + 0.5 * (t.learning_rate - t.min_lr) * (
        1.0 + math.cos(math.pi * progress)
    )


def resolve_amp_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    name = dtype_name.lower()
    if name == "auto":
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float32
    if name == "float32":
        return torch.float32
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float16":
        raise ValueError(
            "dtype 'float16' is not supported; use 'float32', 'bfloat16', or 'auto'"
        )
    raise ValueError(
        f"unknown dtype {dtype_name!r}; expected 'auto', 'float32', or 'bfloat16'"
    )


def train(cfg: Config, compile_model: bool = False) -> dict:
    t = cfg.train
    if t.max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {t.max_steps}")
    if t.batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {t.batch_size}")
    if t.grad_accum_steps < 1:
        raise ValueError(f"grad_accum_steps must be >= 1, got {t.grad_accum_steps}")
    if t.eval_iters < 1:
        raise ValueError(f"eval_iters must be >= 1, got {t.eval_iters}")

    data_dir = Path(t.data_dir)
    out_dir = Path(t.out_dir)
    meta_path = data_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"{meta_path} not found; run `python -m tiny_llm.prepare` first "
            "or pass --data-dir pointing at a prepared dataset"
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if "vocab_size" not in meta:
        raise ValueError(f"{meta_path} is missing required key 'vocab_size'")
    cfg.model.vocab_size = int(meta["vocab_size"])

    set_seed(t.seed)
    device = resolve_device(t.device)
    amp_dtype = resolve_amp_dtype(t.dtype, device)
    use_amp = amp_dtype != torch.float32

    def amp_ctx():
        return torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp)

    train_data = BinaryDataset(
        data_dir / "train.bin", cfg.model.block_size, device=device
    )
    val_data = BinaryDataset(data_dir / "val.bin", cfg.model.block_size, device=device)

    model = GPT(cfg.model).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if compile_model:
        model = torch.compile(model)
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model

    decay_params = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": t.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=t.learning_rate,
        betas=(0.9, 0.95),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "log.csv"
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["step", "train_loss", "val_loss", "lr", "elapsed_s"])

    train_gen = torch.Generator().manual_seed(t.seed)
    eval_seed = t.seed + 1

    @torch.no_grad()
    def estimate_loss() -> dict[str, float]:
        model.eval()
        losses = {}
        for split, dataset in (("train", train_data), ("val", val_data)):
            gen = torch.Generator().manual_seed(eval_seed)
            total = 0.0
            for _ in range(t.eval_iters):
                x, y = dataset.get_batch(t.batch_size, generator=gen)
                with amp_ctx():
                    _, loss = model(x, y)
                total += loss.item()
            losses[split] = total / t.eval_iters
        model.train()
        return losses

    tokens_per_step = t.batch_size * t.grad_accum_steps * cfg.model.block_size
    print(
        f"device={device} dtype={amp_dtype} params={n_params:,} "
        f"train_tokens={len(train_data):,} val_tokens={len(val_data):,}"
    )
    print(
        f"steps={t.max_steps} batch_size={t.batch_size} "
        f"grad_accum={t.grad_accum_steps} block_size={cfg.model.block_size} "
        f"tokens/step={tokens_per_step:,}"
    )
    if compile_model:
        print("torch.compile enabled")

    best_val = float("inf")
    best_step = 0
    best_path = out_dir / "best.pt"
    latest_path = out_dir / "latest.pt"
    t_start = time.perf_counter()

    model.train()
    for step in range(t.max_steps):
        t_step = time.perf_counter()
        lr = get_lr(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(t.grad_accum_steps):
            x, y = train_data.get_batch(t.batch_size, generator=train_gen)
            with amp_ctx():
                _, loss = model(x, y)
            loss = loss / t.grad_accum_steps
            loss.backward()
            loss_sum += loss.detach().item()
        if t.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip)
        optimizer.step()
        step_time = time.perf_counter() - t_step
        step_num = step + 1
        elapsed = time.perf_counter() - t_start

        if t.log_interval > 0 and (
            step_num % t.log_interval == 0 or step_num == t.max_steps
        ):
            tok_s = tokens_per_step / max(step_time, 1e-9)
            print(
                f"step {step_num:5d}/{t.max_steps} | train loss {loss_sum:.4f} | "
                f"lr {lr:.2e} | {tok_s:,.0f} tok/s | {elapsed:.1f}s"
            )

        if (t.eval_interval > 0 and step_num % t.eval_interval == 0) or (
            step_num == t.max_steps
        ):
            losses = estimate_loss()
            elapsed = time.perf_counter() - t_start
            train_loss = losses["train"]
            val_loss = losses["val"]
            improved = val_loss < best_val
            if improved:
                best_val = val_loss
                best_step = step_num
            payload = {
                "model": {
                    k: v.detach().cpu() for k, v in raw_model.state_dict().items()
                },
                "model_config": asdict(cfg.model),
                "step": step_num,
                "val_loss": val_loss,
                "train_config": asdict(cfg.train),
            }
            torch.save(payload, latest_path)
            if improved:
                torch.save(payload, best_path)
            with open(log_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    [
                        step_num,
                        f"{train_loss:.6f}",
                        f"{val_loss:.6f}",
                        f"{lr:.6e}",
                        f"{elapsed:.2f}",
                    ]
                )
            marker = " *best*" if improved else ""
            print(
                f"eval step {step_num:5d} | train loss {train_loss:.4f} | "
                f"val loss {val_loss:.4f} | lr {lr:.2e} | {elapsed:.1f}s{marker}"
            )

    total_time = time.perf_counter() - t_start
    print(
        f"done in {total_time:.1f}s | best val loss {best_val:.4f} at step {best_step}"
    )
    print(f"  best checkpoint:   {best_path}")
    print(f"  latest checkpoint: {latest_path}")
    print(f"  log:               {log_path}")
    return {
        "best_val_loss": best_val,
        "best_step": best_step,
        "best_path": str(best_path),
        "latest_path": str(latest_path),
        "log_path": str(log_path),
        "elapsed_s": total_time,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a tiny GPT language model.")
    parser.add_argument(
        "--config", default="configs/tiny.toml", help="path to TOML config"
    )
    parser.add_argument("--data-dir", default=None, help="override [train].data_dir")
    parser.add_argument("--out-dir", default=None, help="override [train].out_dir")
    parser.add_argument(
        "--max-steps", type=int, default=None, help="override [train].max_steps"
    )
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=None,
        help="override [train].eval_interval",
    )
    parser.add_argument(
        "--eval-iters", type=int, default=None, help="override [train].eval_iters"
    )
    parser.add_argument(
        "--batch-size", type=int, default=None, help="override [train].batch_size"
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=None,
        help="override [train].grad_accum_steps",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="override [train].learning_rate",
    )
    parser.add_argument(
        "--min-lr", type=float, default=None, help="override [train].min_lr"
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=None,
        help="override [train].warmup_steps",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=None,
        help="override [train].weight_decay",
    )
    parser.add_argument(
        "--grad-clip", type=float, default=None, help="override [train].grad_clip"
    )
    parser.add_argument("--seed", type=int, default=None, help="override [train].seed")
    parser.add_argument(
        "--device",
        default=None,
        help="override [train].device (auto, cpu, cuda, mps)",
    )
    parser.add_argument(
        "--dtype",
        default=None,
        help="override [train].dtype (auto, float32, bfloat16)",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=None,
        help="override [train].log_interval",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="compile the model with torch.compile",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
    except FileNotFoundError:
        raise SystemExit(f"error: config file not found: {args.config}") from None
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from None

    overrides = {
        "data_dir": args.data_dir,
        "out_dir": args.out_dir,
        "max_steps": args.max_steps,
        "eval_interval": args.eval_interval,
        "eval_iters": args.eval_iters,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "learning_rate": args.learning_rate,
        "min_lr": args.min_lr,
        "warmup_steps": args.warmup_steps,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "seed": args.seed,
        "device": args.device,
        "dtype": args.dtype,
        "log_interval": args.log_interval,
    }
    for key, value in overrides.items():
        if value is not None:
            setattr(cfg.train, key, value)

    try:
        train(cfg, compile_model=args.compile)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
