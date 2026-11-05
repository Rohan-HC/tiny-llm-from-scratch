"""LoRA fine-tuning runner for the name-extraction task."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from .generate import load_model
from .lora import (
    apply_lora,
    count_trainable_params,
    lora_parameters,
    save_lora,
)
from .tasks import build_name_task
from .tokenizer import BPETokenizer
from .utils import resolve_device, set_seed


def batched_greedy_generate(
    model,
    prompts_ids: list[list[int]],
    max_new_tokens: int = 8,
    eos_id: int | None = None,
    block_size: int = 128,
    device: torch.device | str = "cpu",
) -> list[list[int]]:
    """Greedily generate up to ``max_new_tokens`` tokens for a batch of prompts."""
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
    if not prompts_ids:
        return []
    device = torch.device(device)
    prompts = [
        [int(tok) for tok in prompt] if len(prompt) > 0 else [0]
        for prompt in prompts_ids
    ]
    prompt_lens = [len(prompt) for prompt in prompts]
    max_len = max(prompt_lens)
    if max_len > block_size - max_new_tokens:
        raise ValueError(
            f"prompt length {max_len} plus max_new_tokens {max_new_tokens} "
            f"exceeds block_size {block_size}"
        )
    if max_new_tokens == 0:
        return [[] for _ in prompts]

    batch_size = len(prompts)
    total_len = max_len + max_new_tokens
    seq = torch.zeros((batch_size, total_len), dtype=torch.long, device=device)
    for i, prompt in enumerate(prompts):
        seq[i, : len(prompt)] = torch.tensor(
            prompt, dtype=torch.long, device=device
        )

    generated: list[list[int]] = [[] for _ in range(batch_size)]
    finished = [False] * batch_size
    row_idx = torch.arange(batch_size, device=device)
    was_training = getattr(model, "training", False)
    if hasattr(model, "eval"):
        model.eval()
    try:
        with torch.no_grad():
            for step in range(max_new_tokens):
                if all(finished):
                    break
                input_len = max_len + step
                logits, _ = model(seq[:, :input_len])
                positions = torch.tensor(
                    [prompt_lens[i] + step - 1 for i in range(batch_size)],
                    dtype=torch.long,
                    device=device,
                )
                next_tokens = logits[row_idx, positions].argmax(dim=-1).tolist()
                for i in range(batch_size):
                    if finished[i]:
                        continue
                    token = next_tokens[i]
                    if eos_id is not None and token == eos_id:
                        finished[i] = True
                        continue
                    generated[i].append(token)
                    seq[i, prompt_lens[i] + step] = token
    finally:
        if was_training and hasattr(model, "train"):
            model.train()
    return generated


def evaluate_task(
    model,
    tokenizer,
    examples,
    block_size: int,
    device: torch.device | str,
    max_new_tokens: int = 8,
    batch_size: int = 32,
) -> dict:
    """Evaluate greedy answer accuracy and target-token loss on a task split."""
    if not examples:
        raise ValueError("examples must not be empty")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    device = torch.device(device)
    special_to_id = getattr(tokenizer, "special_to_id", None)
    eos_id = (
        special_to_id.get("<|endoftext|>")
        if isinstance(special_to_id, dict)
        else None
    )

    model.eval()
    predictions: list[str] = []
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            generated = batched_greedy_generate(
                model,
                [example["prompt_ids"] for example in batch],
                max_new_tokens=max_new_tokens,
                eos_id=eos_id,
                block_size=block_size,
                device=device,
            )
            for ids in generated:
                predictions.append(tokenizer.decode(ids).strip())

        total_loss = 0.0
        total_tokens = 0
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            max_len = max(
                max(len(example["input_ids"]), len(example["labels"]))
                for example in batch
            )
            input_ids = torch.zeros(
                (len(batch), max_len), dtype=torch.long, device=device
            )
            labels = torch.full(
                (len(batch), max_len), -100, dtype=torch.long, device=device
            )
            for i, example in enumerate(batch):
                ids = example["input_ids"]
                lbl = example["labels"]
                input_ids[i, : len(ids)] = torch.tensor(
                    ids, dtype=torch.long, device=device
                )
                labels[i, : len(lbl)] = torch.tensor(
                    lbl, dtype=torch.long, device=device
                )
            logits, _ = model(input_ids)
            vocab_size = logits.size(-1)
            loss_sum = F.cross_entropy(
                logits[:, :-1].reshape(-1, vocab_size),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            total_loss += float(loss_sum.item())
            total_tokens += int((labels[:, 1:] != -100).sum().item())

    target_loss = total_loss / total_tokens if total_tokens > 0 else 0.0
    target_perplexity = math.exp(target_loss)
    correct = sum(
        1
        for prediction, example in zip(predictions, examples)
        if prediction.lower() == example["answer"].lower()
    )
    accuracy = correct / len(examples)
    return {
        "accuracy": accuracy,
        "target_loss": target_loss,
        "target_perplexity": target_perplexity,
        "predictions": predictions,
    }


def _lr_at_step(step: int, steps: int, lr: float) -> float:
    warmup_steps = max(1, steps // 10)
    min_lr = 0.1 * lr
    if step < warmup_steps:
        return lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def run_finetune(
    base_checkpoint="checkpoints/phase2/clean/best.pt",
    tokenizer_path="data/phase2/tokenizer.json",
    cleaned_dir="data/cleaned",
    out_dir="checkpoints/phase3/lora",
    results_path="reports/phase3_lora_results.json",
    lora_r=8,
    lora_alpha=16,
    lora_dropout=0.0,
    target_modules=("qkv", "proj", "fc"),
    lr=1e-3,
    weight_decay=0.0,
    steps=600,
    batch_size=16,
    eval_interval=100,
    max_train=4000,
    max_eval=1000,
    max_new_tokens=8,
    seed=1337,
    device="auto",
) -> dict:
    """LoRA fine-tune a base checkpoint on the name-extraction task."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if eval_interval < 0:
        raise ValueError(f"eval_interval must be >= 0, got {eval_interval}")
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")

    cleaned_path = Path(cleaned_dir)
    train_path = cleaned_path / "train.txt"
    val_path = cleaned_path / "val.txt"
    if not train_path.exists():
        raise FileNotFoundError(
            f"{train_path} not found; run `python -m tiny_llm.clean` first"
        )
    if not val_path.exists():
        raise FileNotFoundError(
            f"{val_path} not found; run `python -m tiny_llm.clean` first"
        )
    train_text = train_path.read_text(encoding="utf-8")
    val_text = val_path.read_text(encoding="utf-8")

    tokenizer_file = Path(tokenizer_path)
    if not tokenizer_file.exists():
        raise FileNotFoundError(
            f"tokenizer not found: {tokenizer_file}; "
            "run `python -m tiny_llm.experiment` first or pass --tokenizer"
        )
    tokenizer = BPETokenizer.load(tokenizer_file)

    device = resolve_device(device)
    base_model, _ = load_model(base_checkpoint, device)
    block_size = base_model.cfg.block_size

    task = build_name_task(
        train_text,
        val_text,
        tokenizer,
        block_size=block_size,
        max_train=max_train,
        max_eval=max_eval,
        seed=seed,
    )
    train_examples = task["train"]
    eval_examples = task["eval"]
    if not train_examples:
        raise ValueError("name task produced no training examples")
    if not eval_examples:
        raise ValueError("name task produced no eval examples")

    baseline = evaluate_task(
        base_model,
        tokenizer,
        eval_examples,
        block_size,
        device,
        max_new_tokens=max_new_tokens,
    )

    set_seed(seed)
    model = apply_lora(
        base_model,
        r=lora_r,
        alpha=lora_alpha,
        dropout=lora_dropout,
        target_modules=tuple(target_modules),
    )
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = count_trainable_params(model)
    lora_params = lora_parameters(model)

    set_seed(seed)
    optimizer = torch.optim.AdamW(
        lora_params, lr=lr, weight_decay=weight_decay
    )
    generator = torch.Generator().manual_seed(seed)
    order: list[int] = []
    order_pos = 0

    def sample_batch() -> list[dict]:
        nonlocal order, order_pos
        chosen: list[int] = []
        while len(chosen) < batch_size:
            if order_pos >= len(order):
                order = torch.randperm(
                    len(train_examples), generator=generator
                ).tolist()
                order_pos = 0
            take = min(batch_size - len(chosen), len(order) - order_pos)
            chosen.extend(order[order_pos : order_pos + take])
            order_pos += take
        return [train_examples[i] for i in chosen]

    def make_batch(batch: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
        max_len = max(
            max(len(example["input_ids"]), len(example["labels"]))
            for example in batch
        )
        x = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
        y = torch.full(
            (len(batch), max_len), -100, dtype=torch.long, device=device
        )
        for i, example in enumerate(batch):
            ids = example["input_ids"]
            lbl = example["labels"]
            x[i, : len(ids)] = torch.tensor(
                ids, dtype=torch.long, device=device
            )
            y[i, : len(lbl)] = torch.tensor(
                lbl, dtype=torch.long, device=device
            )
        return x, y

    out_dir_path = Path(out_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)
    adapter_path = out_dir_path / "adapter.pt"

    curve: list[dict] = [
        {
            "step": 0,
            "eval_accuracy": float(baseline["accuracy"]),
            "eval_loss": float(baseline["target_loss"]),
            "train_loss": None,
        }
    ]
    best_accuracy = -1.0
    best_loss = float("inf")
    best_step = 0
    best_state: dict[str, torch.Tensor] | None = None

    def lora_state_dict() -> dict[str, torch.Tensor]:
        return {
            name: param.detach().cpu().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    running_loss = 0.0
    running_count = 0
    model.train()
    for step in range(steps):
        step_lr = _lr_at_step(step, steps, lr)
        for group in optimizer.param_groups:
            group["lr"] = step_lr
        optimizer.zero_grad(set_to_none=True)
        batch = sample_batch()
        x, y = make_batch(batch)
        logits, _ = model(x)
        vocab_size = logits.size(-1)
        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, vocab_size),
            y[:, 1:].reshape(-1),
            ignore_index=-100,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        optimizer.step()
        running_loss += float(loss.detach().item())
        running_count += 1

        step_num = step + 1
        if (eval_interval > 0 and step_num % eval_interval == 0) or (
            step_num == steps
        ):
            eval_result = evaluate_task(
                model,
                tokenizer,
                eval_examples,
                block_size,
                device,
                max_new_tokens=max_new_tokens,
            )
            model.train()
            train_loss = (
                running_loss / running_count if running_count > 0 else None
            )
            running_loss = 0.0
            running_count = 0
            curve.append(
                {
                    "step": step_num,
                    "eval_accuracy": float(eval_result["accuracy"]),
                    "eval_loss": float(eval_result["target_loss"]),
                    "train_loss": (
                        float(train_loss) if train_loss is not None else None
                    ),
                }
            )
            improved = (
                best_state is None
                or eval_result["accuracy"] > best_accuracy
                or (
                    eval_result["accuracy"] == best_accuracy
                    and eval_result["target_loss"] < best_loss
                )
            )
            if improved:
                best_accuracy = float(eval_result["accuracy"])
                best_loss = float(eval_result["target_loss"])
                best_step = step_num
                best_state = lora_state_dict()
                save_lora(
                    model,
                    adapter_path,
                    {
                        "r": int(lora_r),
                        "alpha": float(lora_alpha),
                        "dropout": float(lora_dropout),
                        "target_modules": [str(m) for m in target_modules],
                        "base_checkpoint": str(base_checkpoint),
                        "tokenizer": str(tokenizer_path),
                        "step": int(step_num),
                        "eval_accuracy": float(eval_result["accuracy"]),
                        "eval_loss": float(eval_result["target_loss"]),
                    },
                )

    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    model.eval()
    lora_eval = evaluate_task(
        model,
        tokenizer,
        eval_examples,
        block_size,
        device,
        max_new_tokens=max_new_tokens,
    )

    baseline_accuracy = float(baseline["accuracy"])
    baseline_loss = float(baseline["target_loss"])
    baseline_perplexity = float(baseline["target_perplexity"])
    lora_accuracy = float(lora_eval["accuracy"])
    lora_loss = float(lora_eval["target_loss"])
    lora_perplexity = float(lora_eval["target_perplexity"])
    accuracy_delta = lora_accuracy - baseline_accuracy
    loss_delta = baseline_loss - lora_loss
    perplexity_ratio = (
        baseline_perplexity / lora_perplexity
        if lora_perplexity != 0.0
        else float("inf")
    )

    samples = []
    for i, example in enumerate(eval_examples[:8]):
        baseline_prediction = baseline["predictions"][i]
        lora_prediction = lora_eval["predictions"][i]
        gold = example["answer"]
        samples.append(
            {
                "prompt": example["prompt"][:200],
                "gold": gold,
                "baseline_prediction": baseline_prediction,
                "lora_prediction": lora_prediction,
                "baseline_correct": (
                    baseline_prediction.lower() == gold.lower()
                ),
                "lora_correct": lora_prediction.lower() == gold.lower(),
            }
        )

    stats = task["stats"]
    results = {
        "config": {
            "base_checkpoint": str(base_checkpoint),
            "tokenizer": str(tokenizer_path),
            "cleaned_dir": str(cleaned_dir),
            "lora_r": int(lora_r),
            "lora_alpha": float(lora_alpha),
            "lora_dropout": float(lora_dropout),
            "target_modules": [str(m) for m in target_modules],
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "steps": int(steps),
            "batch_size": int(batch_size),
            "eval_interval": int(eval_interval),
            "seed": int(seed),
            "max_new_tokens": int(max_new_tokens),
            "device": str(device),
        },
        "task": {
            "name": "name_extraction",
            "question": str(task["question"]),
            "n_train": int(stats["n_train"]),
            "n_eval": int(stats["n_eval"]),
            "avg_prompt_tokens": float(stats["avg_prompt_tokens"]),
            "avg_target_tokens": float(stats["avg_target_tokens"]),
            "unique_train_names": int(stats["unique_train_names"]),
            "unique_eval_names": int(stats["unique_eval_names"]),
            "majority_name": str(stats["majority_name"]),
            "majority_baseline_accuracy": float(
                stats["majority_baseline_accuracy"]
            ),
        },
        "model": {
            "total_params": int(total_params),
            "trainable_params": int(trainable_params),
            "trainable_fraction": (
                float(trainable_params / total_params)
                if total_params
                else 0.0
            ),
        },
        "baseline": {
            "accuracy": baseline_accuracy,
            "target_loss": baseline_loss,
            "target_perplexity": baseline_perplexity,
        },
        "lora": {
            "best_step": int(best_step),
            "accuracy": lora_accuracy,
            "target_loss": lora_loss,
            "target_perplexity": lora_perplexity,
        },
        "comparison": {
            "accuracy_delta": float(accuracy_delta),
            "accuracy_gain_pct_points": float(100.0 * accuracy_delta),
            "loss_delta": float(loss_delta),
            "perplexity_ratio": float(perplexity_ratio),
        },
        "curve": curve,
        "samples": samples,
    }

    results_file = Path(results_path)
    results_file.parent.mkdir(parents=True, exist_ok=True)
    results_file.write_text(json.dumps(results, indent=2), encoding="utf-8")

    fraction = trainable_params / total_params if total_params else 0.0
    print("Phase 3 LoRA fine-tuning summary")
    print(f"{'metric':<20}{'baseline':>12}{'lora':>12}")
    print(
        f"{'accuracy':<20}{baseline_accuracy:>12.4f}{lora_accuracy:>12.4f}"
    )
    print(f"{'target loss':<20}{baseline_loss:>12.4f}{lora_loss:>12.4f}")
    print(
        f"{'target perplexity':<20}"
        f"{baseline_perplexity:>12.4f}{lora_perplexity:>12.4f}"
    )
    print(
        f"trainable params: {trainable_params:,} / {total_params:,} "
        f"({100.0 * fraction:.2f}%)"
    )
    print(f"best step: {best_step}")
    print(f"adapter: {adapter_path}")
    print(f"results: {results_file}")
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LoRA fine-tune a tiny-llm checkpoint on name extraction."
    )
    parser.add_argument(
        "--base-checkpoint", default="checkpoints/phase2/clean/best.pt"
    )
    parser.add_argument("--tokenizer", default="data/phase2/tokenizer.json")
    parser.add_argument("--cleaned-dir", default="data/cleaned")
    parser.add_argument("--out-dir", default="checkpoints/phase3/lora")
    parser.add_argument("--results", default="reports/phase3_lora_results.json")
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--max-train", type=int, default=4000)
    parser.add_argument("--max-eval", type=int, default=1000)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="auto")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_finetune(
            base_checkpoint=args.base_checkpoint,
            tokenizer_path=args.tokenizer,
            cleaned_dir=args.cleaned_dir,
            out_dir=args.out_dir,
            results_path=args.results,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            lr=args.lr,
            weight_decay=args.weight_decay,
            steps=args.steps,
            batch_size=args.batch_size,
            eval_interval=args.eval_interval,
            max_train=args.max_train,
            max_eval=args.max_eval,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
            device=args.device,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
