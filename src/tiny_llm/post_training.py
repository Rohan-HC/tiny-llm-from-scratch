"""Post-training and alignment: full fine-tuning, DPO, and GRPO.

Three experiments share the 940k TinyStories checkpoint and the name-extraction
task:

- Full fine-tuning + catastrophic forgetting: all parameters are trained on
  the name task for a short budget. Name accuracy and general TinyStories
  validation loss are measured before and after, and the validation-loss
  change (forgetting delta) is compared with a LoRA run of the same budget.
- DPO: preference pairs use the correct name answer as ``chosen`` and a
  deterministic wrong name as ``rejected``. A LoRA SFT model is trained
  first; DPO then optimizes the sigmoid preference loss against the frozen
  SFT reference log-probabilities. Evaluation reports name accuracy, target
  loss, preference accuracy, margin, and win rate against the SFT baseline.
- GRPO: a LoRA policy (optionally initialized with a short SFT run) samples
  ``group_size`` completions per prompt, rewards exact-match name answers,
  normalizes advantages within each group, and optimizes a PPO-style clipped
  objective with a per-token KL penalty against the frozen reference policy.

The CLI writes ``reports/phase9_post_training_results.json``.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .evals import evaluate_perplexity
from .finetune import _lr_at_step, evaluate_task
from .generate import load_model
from .lora import apply_lora, count_trainable_params, lora_parameters
from .tasks import build_name_task
from .tokenizer import BPETokenizer
from .utils import resolve_device, set_seed

_EOT = "<|endoftext|>"


def _make_batch(batch: list[dict], device: torch.device):
    max_len = max(
        max(len(example["input_ids"]), len(example["labels"]))
        for example in batch
    )
    x = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
    y = torch.full((len(batch), max_len), -100, dtype=torch.long, device=device)
    for i, example in enumerate(batch):
        ids = example["input_ids"]
        lbl = example["labels"]
        x[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        y[i, : len(lbl)] = torch.tensor(lbl, dtype=torch.long, device=device)
    return x, y


class _ExampleSampler:
    """Deterministic shuffled minibatch sampler over a list of examples."""

    def __init__(self, examples: list, batch_size: int, seed: int) -> None:
        if not examples:
            raise ValueError("examples must not be empty")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.examples = examples
        self.batch_size = int(batch_size)
        self.generator = torch.Generator().manual_seed(seed)
        self.order: list[int] = []
        self.pos = 0

    def next_batch(self) -> list:
        chosen: list[int] = []
        while len(chosen) < self.batch_size:
            if self.pos >= len(self.order):
                self.order = torch.randperm(
                    len(self.examples), generator=self.generator
                ).tolist()
                self.pos = 0
            take = min(
                self.batch_size - len(chosen), len(self.order) - self.pos
            )
            chosen.extend(self.order[self.pos : self.pos + take])
            self.pos += take
        return [self.examples[i] for i in chosen]


def _load_assets(
    base_checkpoint,
    tokenizer_path,
    cleaned_dir,
    device: torch.device,
    max_train: int,
    max_eval: int,
    seed: int,
):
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
    if not task["train"]:
        raise ValueError("name task produced no training examples")
    if not task["eval"]:
        raise ValueError("name task produced no eval examples")
    return tokenizer, base_model, task


def _evaluate_val(
    model,
    data_dir,
    device: torch.device,
    batch_size: int,
    max_batches: int,
    seed: int,
) -> dict:
    result = evaluate_perplexity(
        model,
        data_dir,
        device,
        batch_size=batch_size,
        max_batches=max_batches,
        seed=seed,
    )
    return {
        "loss": float(result["loss"]),
        "perplexity": float(result["perplexity"]),
        "n_tokens": int(result["n_tokens"]),
        "n_batches": int(result["n_batches"]),
        "ci": result["ci"],
    }


def _train_supervised(
    model,
    train_examples: list[dict],
    eval_examples: list[dict],
    tokenizer,
    block_size: int,
    device: torch.device,
    params: list[torch.nn.Parameter],
    lr: float,
    weight_decay: float,
    steps: int,
    batch_size: int,
    eval_interval: int,
    max_new_tokens: int,
    seed: int,
    baseline_eval: dict,
    full_state: bool = False,
    val_data_dir=None,
    val_batches: int = 50,
    val_batch_size: int = 32,
    baseline_val_loss: float | None = None,
) -> dict:
    """Supervised fine-tuning loop shared by full FT, LoRA, and SFT."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if eval_interval < 0:
        raise ValueError(f"eval_interval must be >= 0, got {eval_interval}")

    set_seed(seed)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sampler = _ExampleSampler(train_examples, batch_size, seed)

    initial_val_loss = None
    if val_data_dir is not None:
        if baseline_val_loss is None:
            initial_val_loss = _evaluate_val(
                model,
                val_data_dir,
                device,
                val_batch_size,
                val_batches,
                seed + 1,
            )["loss"]
        else:
            initial_val_loss = float(baseline_val_loss)

    curve: list[dict] = [
        {
            "step": 0,
            "eval_accuracy": float(baseline_eval["accuracy"]),
            "eval_loss": float(baseline_eval["target_loss"]),
            "train_loss": None,
            "val_loss": initial_val_loss,
        }
    ]
    best_accuracy = -1.0
    best_loss = float("inf")
    best_step = 0
    best_state: dict[str, torch.Tensor] | None = None

    def snapshot() -> dict[str, torch.Tensor]:
        if full_state:
            return {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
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
        batch = sampler.next_batch()
        x, y = _make_batch(batch, device)
        logits, _ = model(x)
        vocab_size = logits.size(-1)
        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, vocab_size),
            y[:, 1:].reshape(-1),
            ignore_index=-100,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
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
            val_loss = None
            if val_data_dir is not None:
                val_loss = _evaluate_val(
                    model,
                    val_data_dir,
                    device,
                    val_batch_size,
                    val_batches,
                    seed + 1,
                )["loss"]
                model.train()
            curve.append(
                {
                    "step": step_num,
                    "eval_accuracy": float(eval_result["accuracy"]),
                    "eval_loss": float(eval_result["target_loss"]),
                    "train_loss": (
                        float(train_loss) if train_loss is not None else None
                    ),
                    "val_loss": val_loss,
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
                best_state = snapshot()

    if best_state is not None:
        if full_state:
            model.load_state_dict(best_state)
        else:
            model.load_state_dict(best_state, strict=False)
    model.eval()
    final_eval = evaluate_task(
        model,
        tokenizer,
        eval_examples,
        block_size,
        device,
        max_new_tokens=max_new_tokens,
    )
    return {
        "best_step": int(best_step),
        "accuracy": float(final_eval["accuracy"]),
        "target_loss": float(final_eval["target_loss"]),
        "target_perplexity": float(final_eval["target_perplexity"]),
        "curve": curve,
        "predictions": final_eval["predictions"],
    }


def _run_full_finetune(
    base_model,
    tokenizer,
    task,
    data_dir,
    steps: int = 300,
    batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    eval_interval: int = 100,
    max_new_tokens: int = 8,
    val_batches: int = 50,
    val_batch_size: int = 32,
    seed: int = 1337,
    device: str | torch.device = "cpu",
) -> dict:
    device = torch.device(device)
    model = copy.deepcopy(base_model).to(device)
    model.eval()
    block_size = model.cfg.block_size
    train_examples = task["train"]
    eval_examples = task["eval"]

    before_name = evaluate_task(
        model,
        tokenizer,
        eval_examples,
        block_size,
        device,
        max_new_tokens=max_new_tokens,
    )
    before_val = _evaluate_val(
        model, data_dir, device, val_batch_size, val_batches, seed + 1
    )

    set_seed(seed)
    for param in model.parameters():
        param.requires_grad = True
    params = [param for param in model.parameters() if param.requires_grad]
    train_result = _train_supervised(
        model,
        train_examples,
        eval_examples,
        tokenizer,
        block_size,
        device,
        params,
        lr=lr,
        weight_decay=weight_decay,
        steps=steps,
        batch_size=batch_size,
        eval_interval=eval_interval,
        max_new_tokens=max_new_tokens,
        seed=seed,
        baseline_eval=before_name,
        full_state=True,
        val_data_dir=data_dir,
        val_batches=val_batches,
        val_batch_size=val_batch_size,
        baseline_val_loss=before_val["loss"],
    )
    after_val = _evaluate_val(
        model, data_dir, device, val_batch_size, val_batches, seed + 1
    )

    before_accuracy = float(before_name["accuracy"])
    after_accuracy = float(train_result["accuracy"])
    before_loss = float(before_name["target_loss"])
    after_loss = float(train_result["target_loss"])
    val_loss_delta = float(after_val["loss"] - before_val["loss"])
    val_perplexity_ratio = (
        float(after_val["perplexity"] / before_val["perplexity"])
        if before_val["perplexity"] != 0.0
        else 0.0
    )

    samples = []
    for i, example in enumerate(eval_examples[:8]):
        gold = example["answer"]
        before_prediction = before_name["predictions"][i]
        after_prediction = train_result["predictions"][i]
        samples.append(
            {
                "prompt": example["prompt"][:200],
                "gold": gold,
                "before_prediction": before_prediction,
                "after_prediction": after_prediction,
                "before_correct": before_prediction.lower() == gold.lower(),
                "after_correct": after_prediction.lower() == gold.lower(),
            }
        )

    return {
        "config": {
            "steps": int(steps),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "eval_interval": int(eval_interval),
            "max_new_tokens": int(max_new_tokens),
            "val_batches": int(val_batches),
            "val_batch_size": int(val_batch_size),
            "seed": int(seed),
            "device": str(device),
        },
        "model": {
            "total_params": int(sum(p.numel() for p in model.parameters())),
            "trainable_params": int(sum(p.numel() for p in params)),
        },
        "before": {
            "name_accuracy": before_accuracy,
            "name_target_loss": before_loss,
            "name_target_perplexity": float(before_name["target_perplexity"]),
            "val_loss": float(before_val["loss"]),
            "val_perplexity": float(before_val["perplexity"]),
        },
        "after": {
            "name_accuracy": after_accuracy,
            "name_target_loss": after_loss,
            "name_target_perplexity": float(train_result["target_perplexity"]),
            "val_loss": float(after_val["loss"]),
            "val_perplexity": float(after_val["perplexity"]),
        },
        "forgetting": {
            "val_loss_delta": val_loss_delta,
            "val_perplexity_ratio": val_perplexity_ratio,
            "name_accuracy_gain": float(after_accuracy - before_accuracy),
            "name_target_loss_delta": float(after_loss - before_loss),
        },
        "best_step": int(train_result["best_step"]),
        "curve": train_result["curve"],
        "samples": samples,
    }


def _run_lora_baseline(
    base_model,
    tokenizer,
    task,
    data_dir,
    lora_r: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.0,
    target_modules: tuple[str, ...] = ("qkv", "proj", "fc"),
    steps: int = 300,
    batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    eval_interval: int = 100,
    max_new_tokens: int = 8,
    val_batches: int = 50,
    val_batch_size: int = 32,
    seed: int = 1337,
    device: str | torch.device = "cpu",
) -> dict:
    device = torch.device(device)
    model = copy.deepcopy(base_model).to(device)
    model.eval()
    block_size = model.cfg.block_size
    train_examples = task["train"]
    eval_examples = task["eval"]

    before_name = evaluate_task(
        model,
        tokenizer,
        eval_examples,
        block_size,
        device,
        max_new_tokens=max_new_tokens,
    )
    before_val = _evaluate_val(
        model, data_dir, device, val_batch_size, val_batches, seed + 1
    )

    set_seed(seed)
    apply_lora(
        model,
        r=lora_r,
        alpha=lora_alpha,
        dropout=lora_dropout,
        target_modules=tuple(target_modules),
    )
    params = lora_parameters(model)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = count_trainable_params(model)
    train_result = _train_supervised(
        model,
        train_examples,
        eval_examples,
        tokenizer,
        block_size,
        device,
        params,
        lr=lr,
        weight_decay=weight_decay,
        steps=steps,
        batch_size=batch_size,
        eval_interval=eval_interval,
        max_new_tokens=max_new_tokens,
        seed=seed,
        baseline_eval=before_name,
        full_state=False,
        val_data_dir=data_dir,
        val_batches=val_batches,
        val_batch_size=val_batch_size,
        baseline_val_loss=before_val["loss"],
    )
    after_val = _evaluate_val(
        model, data_dir, device, val_batch_size, val_batches, seed + 1
    )

    before_accuracy = float(before_name["accuracy"])
    after_accuracy = float(train_result["accuracy"])
    before_loss = float(before_name["target_loss"])
    after_loss = float(train_result["target_loss"])
    val_loss_delta = float(after_val["loss"] - before_val["loss"])
    val_perplexity_ratio = (
        float(after_val["perplexity"] / before_val["perplexity"])
        if before_val["perplexity"] != 0.0
        else 0.0
    )

    samples = []
    for i, example in enumerate(eval_examples[:8]):
        gold = example["answer"]
        before_prediction = before_name["predictions"][i]
        after_prediction = train_result["predictions"][i]
        samples.append(
            {
                "prompt": example["prompt"][:200],
                "gold": gold,
                "before_prediction": before_prediction,
                "after_prediction": after_prediction,
                "before_correct": before_prediction.lower() == gold.lower(),
                "after_correct": after_prediction.lower() == gold.lower(),
            }
        )

    return {
        "config": {
            "lora_r": int(lora_r),
            "lora_alpha": float(lora_alpha),
            "lora_dropout": float(lora_dropout),
            "target_modules": [str(m) for m in target_modules],
            "steps": int(steps),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "eval_interval": int(eval_interval),
            "max_new_tokens": int(max_new_tokens),
            "val_batches": int(val_batches),
            "val_batch_size": int(val_batch_size),
            "seed": int(seed),
            "device": str(device),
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
        "before": {
            "name_accuracy": before_accuracy,
            "name_target_loss": before_loss,
            "name_target_perplexity": float(before_name["target_perplexity"]),
            "val_loss": float(before_val["loss"]),
            "val_perplexity": float(before_val["perplexity"]),
        },
        "after": {
            "name_accuracy": after_accuracy,
            "name_target_loss": after_loss,
            "name_target_perplexity": float(train_result["target_perplexity"]),
            "val_loss": float(after_val["loss"]),
            "val_perplexity": float(after_val["perplexity"]),
        },
        "forgetting": {
            "val_loss_delta": val_loss_delta,
            "val_perplexity_ratio": val_perplexity_ratio,
            "name_accuracy_gain": float(after_accuracy - before_accuracy),
            "name_target_loss_delta": float(after_loss - before_loss),
        },
        "best_step": int(train_result["best_step"]),
        "curve": train_result["curve"],
        "samples": samples,
    }


def run_full_finetune(
    base_checkpoint="checkpoints/phase2/clean/best.pt",
    tokenizer_path="data/phase2/tokenizer.json",
    cleaned_dir="data/cleaned",
    data_dir="data/phase2/clean",
    steps: int = 300,
    batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    eval_interval: int = 100,
    max_train: int = 4000,
    max_eval: int = 1000,
    max_new_tokens: int = 8,
    val_batches: int = 50,
    val_batch_size: int = 32,
    seed: int = 1337,
    device: str = "auto",
) -> dict:
    """Full fine-tune the base model and measure catastrophic forgetting."""
    device_obj = resolve_device(device)
    set_seed(seed)
    tokenizer, base_model, task = _load_assets(
        base_checkpoint,
        tokenizer_path,
        cleaned_dir,
        device_obj,
        max_train,
        max_eval,
        seed,
    )
    return _run_full_finetune(
        base_model,
        tokenizer,
        task,
        data_dir,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        eval_interval=eval_interval,
        max_new_tokens=max_new_tokens,
        val_batches=val_batches,
        val_batch_size=val_batch_size,
        seed=seed,
        device=device_obj,
    )


def run_lora_baseline(
    base_checkpoint="checkpoints/phase2/clean/best.pt",
    tokenizer_path="data/phase2/tokenizer.json",
    cleaned_dir="data/cleaned",
    data_dir="data/phase2/clean",
    lora_r: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.0,
    target_modules: tuple[str, ...] = ("qkv", "proj", "fc"),
    steps: int = 300,
    batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    eval_interval: int = 100,
    max_train: int = 4000,
    max_eval: int = 1000,
    max_new_tokens: int = 8,
    val_batches: int = 50,
    val_batch_size: int = 32,
    seed: int = 1337,
    device: str = "auto",
) -> dict:
    """LoRA fine-tune the base model and measure forgetting for comparison."""
    device_obj = resolve_device(device)
    set_seed(seed)
    tokenizer, base_model, task = _load_assets(
        base_checkpoint,
        tokenizer_path,
        cleaned_dir,
        device_obj,
        max_train,
        max_eval,
        seed,
    )
    return _run_lora_baseline(
        base_model,
        tokenizer,
        task,
        data_dir,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        eval_interval=eval_interval,
        max_new_tokens=max_new_tokens,
        val_batches=val_batches,
        val_batch_size=val_batch_size,
        seed=seed,
        device=device_obj,
    )


def build_preference_pairs(
    examples: list[dict],
    tokenizer,
    seed: int = 1337,
    max_pairs: int | None = None,
    block_size: int | None = None,
) -> list[dict]:
    """Build DPO pairs: chosen = gold name, rejected = deterministic wrong name."""
    names = sorted({example["answer"] for example in examples})
    if len(names) < 2:
        return []
    rng = random.Random(seed)
    pairs: list[dict] = []
    for example in examples:
        gold = example["answer"]
        candidates = [name for name in names if name != gold]
        wrong = candidates[rng.randrange(len(candidates))]
        rejected_target = f" {wrong}{_EOT}"
        rejected_target_ids = tokenizer.encode(rejected_target)
        rejected_ids = example["prompt_ids"] + rejected_target_ids
        if block_size is not None and len(rejected_ids) > block_size:
            continue
        pairs.append(
            {
                "prompt": example["prompt"],
                "prompt_ids": example["prompt_ids"],
                "answer": gold,
                "rejected_answer": wrong,
                "chosen_ids": example["input_ids"],
                "rejected_ids": rejected_ids,
                "chosen_target_ids": example["target_ids"],
                "rejected_target_ids": rejected_target_ids,
            }
        )
        if max_pairs is not None and len(pairs) >= max_pairs:
            break
    return pairs


def batched_sequence_logprob(
    model,
    prompt_ids_list: list[list[int]],
    target_ids_list: list[list[int]],
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Sum of target-token log-probabilities for a batch of prompt/target pairs."""
    if len(prompt_ids_list) != len(target_ids_list):
        raise ValueError("prompt_ids_list and target_ids_list must have equal length")
    if not prompt_ids_list:
        return torch.zeros(0, device=torch.device(device))
    device = torch.device(device)
    max_len = 0
    for prompt_ids, target_ids in zip(prompt_ids_list, target_ids_list):
        if not prompt_ids:
            raise ValueError("prompt_ids must not be empty")
        if not target_ids:
            raise ValueError("target_ids must not be empty")
        max_len = max(max_len, len(prompt_ids) + len(target_ids))
    input_ids = torch.zeros(
        (len(prompt_ids_list), max_len), dtype=torch.long, device=device
    )
    labels = torch.full(
        (len(prompt_ids_list), max_len), -100, dtype=torch.long, device=device
    )
    for row, (prompt_ids, target_ids) in enumerate(
        zip(prompt_ids_list, target_ids_list)
    ):
        ids = list(prompt_ids) + list(target_ids)
        input_ids[row, : len(ids)] = torch.tensor(
            ids, dtype=torch.long, device=device
        )
        labels[row, len(prompt_ids) : len(ids)] = torch.tensor(
            target_ids, dtype=torch.long, device=device
        )
    logits, _ = model(input_ids)
    log_probs = F.log_softmax(logits[:, :-1].float(), dim=-1)
    targets = labels[:, 1:]
    mask = targets != -100
    safe_targets = targets.clamp(min=0)
    token_log_probs = log_probs.gather(2, safe_targets.unsqueeze(-1)).squeeze(-1)
    token_log_probs = token_log_probs * mask
    return token_log_probs.sum(dim=1)


def sequence_logprob(
    model,
    prompt_ids: list[int],
    target_ids: list[int],
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Sum of target-token log-probabilities for one prompt/target pair."""
    return batched_sequence_logprob(
        model, [prompt_ids], [target_ids], device=device
    )[0]


def dpo_loss(
    policy_logp_chosen: torch.Tensor,
    policy_logp_rejected: torch.Tensor,
    ref_logp_chosen: torch.Tensor,
    ref_logp_rejected: torch.Tensor,
    beta: float = 0.1,
) -> torch.Tensor:
    """DPO sigmoid preference loss."""
    if beta <= 0:
        raise ValueError(f"beta must be > 0, got {beta}")
    logits = (policy_logp_chosen - ref_logp_chosen) - (
        policy_logp_rejected - ref_logp_rejected
    )
    return -F.logsigmoid(beta * logits).mean()


def dpo_metrics(
    policy_logp_chosen: torch.Tensor,
    policy_logp_rejected: torch.Tensor,
    ref_logp_chosen: torch.Tensor,
    ref_logp_rejected: torch.Tensor,
    beta: float = 0.1,
) -> dict:
    """Return DPO loss, preference accuracy, margin, and implicit reward accuracy."""
    logits = (policy_logp_chosen - ref_logp_chosen) - (
        policy_logp_rejected - ref_logp_rejected
    )
    loss = dpo_loss(
        policy_logp_chosen,
        policy_logp_rejected,
        ref_logp_chosen,
        ref_logp_rejected,
        beta=beta,
    )
    margin = policy_logp_chosen - policy_logp_rejected
    return {
        "loss": float(loss.detach().item()),
        "preference_accuracy": float(
            (policy_logp_chosen > policy_logp_rejected).float().mean().item()
        ),
        "mean_margin": float(margin.mean().item()),
        "implicit_reward_accuracy": float((logits > 0).float().mean().item()),
        "mean_logit": float(logits.mean().item()),
    }


def _pair_logprobs(
    model,
    pairs: list[dict],
    device: torch.device,
    batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute chosen/rejected sequence log-probabilities for pairs (no grad)."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    chosen_all: list[torch.Tensor] = []
    rejected_all: list[torch.Tensor] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            prompts = [pair["prompt_ids"] for pair in batch]
            chosen = batched_sequence_logprob(
                model,
                prompts,
                [pair["chosen_target_ids"] for pair in batch],
                device=device,
            )
            rejected = batched_sequence_logprob(
                model,
                prompts,
                [pair["rejected_target_ids"] for pair in batch],
                device=device,
            )
            chosen_all.append(chosen.detach().cpu())
            rejected_all.append(rejected.detach().cpu())
    return torch.cat(chosen_all), torch.cat(rejected_all)


def _run_dpo(
    base_model,
    tokenizer,
    task,
    sft_steps: int = 300,
    dpo_steps: int = 100,
    batch_size: int = 16,
    lr: float = 1e-3,
    dpo_lr: float = 2e-5,
    beta: float = 0.1,
    weight_decay: float = 0.0,
    eval_interval: int = 100,
    max_new_tokens: int = 8,
    max_pairs: int = 1000,
    seed: int = 1337,
    device: str | torch.device = "cpu",
) -> dict:
    if sft_steps < 1:
        raise ValueError(f"sft_steps must be >= 1, got {sft_steps}")
    if dpo_steps < 1:
        raise ValueError(f"dpo_steps must be >= 1, got {dpo_steps}")
    if beta <= 0:
        raise ValueError(f"beta must be > 0, got {beta}")
    device = torch.device(device)
    model = copy.deepcopy(base_model).to(device)
    model.eval()
    block_size = model.cfg.block_size
    train_examples = task["train"]
    eval_examples = task["eval"]

    train_pairs = build_preference_pairs(
        train_examples,
        tokenizer,
        seed=seed,
        max_pairs=max_pairs,
        block_size=block_size,
    )
    eval_pairs = build_preference_pairs(
        eval_examples,
        tokenizer,
        seed=seed + 1,
        max_pairs=None,
        block_size=block_size,
    )
    if not train_pairs:
        raise ValueError("could not build DPO training pairs (need >= 2 names)")
    if not eval_pairs:
        raise ValueError("could not build DPO eval pairs (need >= 2 names)")

    baseline_eval = evaluate_task(
        model,
        tokenizer,
        eval_examples,
        block_size,
        device,
        max_new_tokens=max_new_tokens,
    )
    set_seed(seed)
    apply_lora(
        model,
        r=8,
        alpha=16.0,
        dropout=0.0,
        target_modules=("qkv", "proj", "fc"),
    )
    params = lora_parameters(model)
    sft_result = _train_supervised(
        model,
        train_examples,
        eval_examples,
        tokenizer,
        block_size,
        device,
        params,
        lr=lr,
        weight_decay=weight_decay,
        steps=sft_steps,
        batch_size=batch_size,
        eval_interval=eval_interval,
        max_new_tokens=max_new_tokens,
        seed=seed,
        baseline_eval=baseline_eval,
        full_state=False,
    )
    model.eval()

    ref_train_chosen, ref_train_rejected = _pair_logprobs(
        model, train_pairs, device, batch_size=batch_size
    )
    for pair, chosen_lp, rejected_lp in zip(
        train_pairs, ref_train_chosen.tolist(), ref_train_rejected.tolist()
    ):
        pair["ref_chosen_logp"] = float(chosen_lp)
        pair["ref_rejected_logp"] = float(rejected_lp)

    sft_eval_chosen, sft_eval_rejected = _pair_logprobs(
        model, eval_pairs, device, batch_size=batch_size
    )
    sft_pref_accuracy = float(
        (sft_eval_chosen > sft_eval_rejected).float().mean().item()
    )
    sft_margin = float((sft_eval_chosen - sft_eval_rejected).mean().item())

    set_seed(seed + 1000)
    optimizer = torch.optim.AdamW(params, lr=dpo_lr, weight_decay=weight_decay)
    sampler = _ExampleSampler(train_pairs, batch_size, seed + 1000)
    curve: list[dict] = [
        {
            "step": 0,
            "train_loss": None,
            "train_preference_accuracy": None,
            "train_margin": None,
            "eval_preference_accuracy": sft_pref_accuracy,
            "eval_margin": sft_margin,
        }
    ]
    running_loss = 0.0
    running_pref = 0.0
    running_margin = 0.0
    running_count = 0
    model.train()
    for step in range(dpo_steps):
        step_lr = _lr_at_step(step, dpo_steps, dpo_lr)
        for group in optimizer.param_groups:
            group["lr"] = step_lr
        optimizer.zero_grad(set_to_none=True)
        batch = sampler.next_batch()
        prompts = [pair["prompt_ids"] for pair in batch]
        policy_chosen = batched_sequence_logprob(
            model,
            prompts,
            [pair["chosen_target_ids"] for pair in batch],
            device=device,
        )
        policy_rejected = batched_sequence_logprob(
            model,
            prompts,
            [pair["rejected_target_ids"] for pair in batch],
            device=device,
        )
        ref_chosen = torch.tensor(
            [pair["ref_chosen_logp"] for pair in batch],
            dtype=policy_chosen.dtype,
            device=device,
        )
        ref_rejected = torch.tensor(
            [pair["ref_rejected_logp"] for pair in batch],
            dtype=policy_rejected.dtype,
            device=device,
        )
        loss = dpo_loss(
            policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=beta
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        with torch.no_grad():
            margin = policy_chosen - policy_rejected
            running_loss += float(loss.detach().item())
            running_pref += float((margin > 0).float().mean().item())
            running_margin += float(margin.mean().item())
            running_count += 1

        step_num = step + 1
        if (eval_interval > 0 and step_num % eval_interval == 0) or (
            step_num == dpo_steps
        ):
            eval_chosen, eval_rejected = _pair_logprobs(
                model, eval_pairs, device, batch_size=batch_size
            )
            eval_pref = float(
                (eval_chosen > eval_rejected).float().mean().item()
            )
            eval_margin = float((eval_chosen - eval_rejected).mean().item())
            curve.append(
                {
                    "step": step_num,
                    "train_loss": running_loss / running_count,
                    "train_preference_accuracy": running_pref / running_count,
                    "train_margin": running_margin / running_count,
                    "eval_preference_accuracy": eval_pref,
                    "eval_margin": eval_margin,
                }
            )
            running_loss = 0.0
            running_pref = 0.0
            running_margin = 0.0
            running_count = 0
            model.train()

    model.eval()
    dpo_eval = evaluate_task(
        model,
        tokenizer,
        eval_examples,
        block_size,
        device,
        max_new_tokens=max_new_tokens,
    )
    dpo_eval_chosen, dpo_eval_rejected = _pair_logprobs(
        model, eval_pairs, device, batch_size=batch_size
    )
    dpo_pref_accuracy = float(
        (dpo_eval_chosen > dpo_eval_rejected).float().mean().item()
    )
    dpo_margin = float((dpo_eval_chosen - dpo_eval_rejected).mean().item())
    sft_margins = sft_eval_chosen - sft_eval_rejected
    dpo_margins = dpo_eval_chosen - dpo_eval_rejected
    win_rate = float((dpo_margins > sft_margins).float().mean().item())
    tie_rate = float((dpo_margins == sft_margins).float().mean().item())
    dpo_eval_metrics = dpo_metrics(
        dpo_eval_chosen,
        dpo_eval_rejected,
        sft_eval_chosen,
        sft_eval_rejected,
        beta=beta,
    )

    samples = []
    for i, example in enumerate(eval_examples[:8]):
        gold = example["answer"]
        sft_prediction = sft_result["predictions"][i]
        dpo_prediction = dpo_eval["predictions"][i]
        samples.append(
            {
                "prompt": example["prompt"][:200],
                "gold": gold,
                "sft_prediction": sft_prediction,
                "dpo_prediction": dpo_prediction,
                "sft_correct": sft_prediction.lower() == gold.lower(),
                "dpo_correct": dpo_prediction.lower() == gold.lower(),
            }
        )

    sft_section = {
        "best_step": int(sft_result["best_step"]),
        "accuracy": float(sft_result["accuracy"]),
        "target_loss": float(sft_result["target_loss"]),
        "target_perplexity": float(sft_result["target_perplexity"]),
        "preference_accuracy": sft_pref_accuracy,
        "mean_margin": sft_margin,
        "curve": sft_result["curve"],
    }
    dpo_section = {
        "accuracy": float(dpo_eval["accuracy"]),
        "target_loss": float(dpo_eval["target_loss"]),
        "target_perplexity": float(dpo_eval["target_perplexity"]),
        "preference_accuracy": dpo_pref_accuracy,
        "mean_margin": dpo_margin,
        "win_rate_vs_sft": win_rate,
        "tie_rate": tie_rate,
        "dpo_loss": float(dpo_eval_metrics["loss"]),
        "implicit_reward_accuracy": float(
            dpo_eval_metrics["implicit_reward_accuracy"]
        ),
        "curve": curve,
    }
    return {
        "config": {
            "sft_steps": int(sft_steps),
            "dpo_steps": int(dpo_steps),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "dpo_lr": float(dpo_lr),
            "beta": float(beta),
            "weight_decay": float(weight_decay),
            "eval_interval": int(eval_interval),
            "max_new_tokens": int(max_new_tokens),
            "max_pairs": int(max_pairs),
            "n_train_pairs": len(train_pairs),
            "n_eval_pairs": len(eval_pairs),
            "seed": int(seed),
            "device": str(device),
        },
        "sft": sft_section,
        "dpo": dpo_section,
        "comparison": {
            "accuracy_delta": float(
                dpo_section["accuracy"] - sft_section["accuracy"]
            ),
            "target_loss_delta": float(
                dpo_section["target_loss"] - sft_section["target_loss"]
            ),
            "preference_accuracy_delta": float(
                dpo_pref_accuracy - sft_pref_accuracy
            ),
            "margin_delta": float(dpo_margin - sft_margin),
            "win_rate_vs_sft": win_rate,
        },
        "samples": samples,
    }


def run_dpo(
    base_checkpoint="checkpoints/phase2/clean/best.pt",
    tokenizer_path="data/phase2/tokenizer.json",
    cleaned_dir="data/cleaned",
    sft_steps: int = 300,
    dpo_steps: int = 100,
    batch_size: int = 16,
    lr: float = 1e-3,
    dpo_lr: float = 2e-5,
    beta: float = 0.1,
    weight_decay: float = 0.0,
    eval_interval: int = 100,
    max_train: int = 4000,
    max_eval: int = 1000,
    max_new_tokens: int = 8,
    max_pairs: int = 1000,
    seed: int = 1337,
    device: str = "auto",
) -> dict:
    """Train SFT LoRA then DPO on name-answer preference pairs."""
    device_obj = resolve_device(device)
    set_seed(seed)
    tokenizer, base_model, task = _load_assets(
        base_checkpoint,
        tokenizer_path,
        cleaned_dir,
        device_obj,
        max_train,
        max_eval,
        seed,
    )
    return _run_dpo(
        base_model,
        tokenizer,
        task,
        sft_steps=sft_steps,
        dpo_steps=dpo_steps,
        batch_size=batch_size,
        lr=lr,
        dpo_lr=dpo_lr,
        beta=beta,
        weight_decay=weight_decay,
        eval_interval=eval_interval,
        max_new_tokens=max_new_tokens,
        max_pairs=max_pairs,
        seed=seed,
        device=device_obj,
    )


def _sample_from_logits(
    logits: torch.Tensor,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    generator: torch.Generator | None,
) -> torch.Tensor:
    if temperature <= 0:
        return logits.argmax(dim=-1)
    logits = logits / temperature
    if top_k is not None and top_k > 0:
        k = min(int(top_k), logits.size(-1))
        kth = torch.topk(logits, k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        remove = cumulative > top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        mask = remove.scatter(1, sorted_indices, remove)
        logits = logits.masked_fill(mask, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(1)


def batched_sample_generate(
    model,
    prompts_ids: list[list[int]],
    max_new_tokens: int = 8,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    eos_id: int | None = None,
    block_size: int = 128,
    device: str | torch.device = "cpu",
    generator: torch.Generator | None = None,
) -> list[list[int]]:
    """Sample up to ``max_new_tokens`` tokens per prompt with a shared generator."""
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
                step_logits = logits[row_idx, positions].float()
                next_tokens = _sample_from_logits(
                    step_logits, temperature, top_k, top_p, generator
                ).tolist()
                for i in range(batch_size):
                    if finished[i]:
                        continue
                    token = int(next_tokens[i])
                    if eos_id is not None and token == eos_id:
                        finished[i] = True
                        continue
                    generated[i].append(token)
                    seq[i, prompt_lens[i] + step] = token
    finally:
        if was_training and hasattr(model, "train"):
            model.train()
    return generated


def batched_completion_logprobs(
    model,
    prompts_ids: list[list[int]],
    completions_ids: list[list[int]],
    device: str | torch.device = "cpu",
) -> list[torch.Tensor]:
    """Per-token log-probabilities of each completion given its prompt."""
    if len(prompts_ids) != len(completions_ids):
        raise ValueError("prompts_ids and completions_ids must have equal length")
    device = torch.device(device)
    results: list[torch.Tensor] = [
        torch.zeros(0, device=device) for _ in prompts_ids
    ]
    non_empty: list[tuple[int, list[int], list[int]]] = []
    for index, (prompt_ids, completion_ids) in enumerate(
        zip(prompts_ids, completions_ids)
    ):
        if not prompt_ids:
            raise ValueError("prompt_ids must not be empty")
        if completion_ids:
            non_empty.append((index, prompt_ids, completion_ids))
    if not non_empty:
        return results
    max_len = max(
        len(prompt_ids) + len(completion_ids)
        for _, prompt_ids, completion_ids in non_empty
    )
    input_ids = torch.zeros(
        (len(non_empty), max_len), dtype=torch.long, device=device
    )
    labels = torch.full(
        (len(non_empty), max_len), -100, dtype=torch.long, device=device
    )
    for row, (_, prompt_ids, completion_ids) in enumerate(non_empty):
        ids = list(prompt_ids) + list(completion_ids)
        input_ids[row, : len(ids)] = torch.tensor(
            ids, dtype=torch.long, device=device
        )
        labels[row, len(prompt_ids) : len(ids)] = torch.tensor(
            completion_ids, dtype=torch.long, device=device
        )
    logits, _ = model(input_ids)
    log_probs = F.log_softmax(logits[:, :-1].float(), dim=-1)
    targets = labels[:, 1:]
    mask = targets != -100
    safe_targets = targets.clamp(min=0)
    token_log_probs = log_probs.gather(2, safe_targets.unsqueeze(-1)).squeeze(-1)
    token_log_probs = token_log_probs * mask
    for row, (index, prompt_ids, completion_ids) in enumerate(non_empty):
        start = len(prompt_ids) - 1
        results[index] = token_log_probs[
            row, start : start + len(completion_ids)
        ]
    return results


def compute_group_advantages(
    rewards: list[float], group_size: int, eps: float = 1e-6
) -> list[float]:
    """Normalize rewards within each group to zero-mean unit-variance advantages."""
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    if len(rewards) % group_size != 0:
        raise ValueError(
            f"len(rewards)={len(rewards)} is not divisible by group_size={group_size}"
        )
    advantages: list[float] = []
    for start in range(0, len(rewards), group_size):
        group = [float(value) for value in rewards[start : start + group_size]]
        mean = sum(group) / len(group)
        variance = sum((value - mean) ** 2 for value in group) / len(group)
        std = math.sqrt(variance)
        if std < eps:
            advantages.extend(0.0 for _ in group)
        else:
            advantages.extend((value - mean) / (std + eps) for value in group)
    return advantages


def grpo_loss(
    new_logprobs: list[torch.Tensor],
    old_logprobs: list[torch.Tensor],
    ref_logprobs: list[torch.Tensor],
    advantages: list[float],
    clip_eps: float = 0.2,
    kl_beta: float = 0.01,
) -> tuple[torch.Tensor, dict]:
    """PPO-style clipped GRPO objective with a per-token k3 KL penalty."""
    if clip_eps <= 0:
        raise ValueError(f"clip_eps must be > 0, got {clip_eps}")
    if kl_beta < 0:
        raise ValueError(f"kl_beta must be >= 0, got {kl_beta}")
    if not (
        len(new_logprobs) == len(old_logprobs) == len(ref_logprobs) == len(advantages)
    ):
        raise ValueError("all GRPO input lists must have equal length")
    total_loss: torch.Tensor | None = None
    total_tokens = 0
    ratio_sum = 0.0
    kl_sum = 0.0
    surrogate_sum = 0.0
    clipped_count = 0
    for new_lp, old_lp, ref_lp, advantage in zip(
        new_logprobs, old_logprobs, ref_logprobs, advantages
    ):
        if new_lp.numel() == 0:
            continue
        old_lp = old_lp.detach()
        ref_lp = ref_lp.detach()
        ratio = torch.exp(new_lp - old_lp)
        adv = torch.as_tensor(
            float(advantage), dtype=new_lp.dtype, device=new_lp.device
        )
        surrogate = torch.minimum(
            ratio * adv,
            torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv,
        )
        log_ratio_ref = ref_lp - new_lp
        kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0
        sequence_loss = -(surrogate.mean() + kl_beta * kl.mean())
        count = int(new_lp.numel())
        weighted = sequence_loss * count
        total_loss = weighted if total_loss is None else total_loss + weighted
        total_tokens += count
        with torch.no_grad():
            ratio_sum += float(ratio.sum().item())
            kl_sum += float(kl.sum().item())
            surrogate_sum += float(surrogate.sum().item())
            clipped_count += int(
                ((ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps))
                .sum()
                .item()
            )
    if total_loss is None:
        return torch.zeros(()), {
            "mean_ratio": 0.0,
            "mean_kl": 0.0,
            "mean_surrogate": 0.0,
            "clipped_fraction": 0.0,
            "tokens": 0,
        }
    loss = total_loss / total_tokens
    stats = {
        "mean_ratio": ratio_sum / total_tokens,
        "mean_kl": kl_sum / total_tokens,
        "mean_surrogate": surrogate_sum / total_tokens,
        "clipped_fraction": clipped_count / total_tokens,
        "tokens": total_tokens,
    }
    return loss, stats


def _sample_reward(
    model,
    examples: list[dict],
    tokenizer,
    block_size: int,
    device: torch.device,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    eos_id: int | None,
    seed: int,
    ref_model=None,
) -> dict:
    if not examples:
        raise ValueError("examples must not be empty")
    generator = torch.Generator(device=device).manual_seed(seed)
    prompts: list[list[int]] = []
    golds: list[str] = []
    for example in examples:
        for _ in range(group_size):
            prompts.append(example["prompt_ids"])
            golds.append(example["answer"])
    completions = batched_sample_generate(
        model,
        prompts,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_id=eos_id,
        block_size=block_size,
        device=device,
        generator=generator,
    )
    rewards: list[float] = []
    decoded: list[str] = []
    for completion, gold in zip(completions, golds):
        text = tokenizer.decode(completion).strip()
        decoded.append(text)
        rewards.append(1.0 if text.lower() == gold.lower() else 0.0)
    group_stds: list[float] = []
    for start in range(0, len(rewards), group_size):
        group = rewards[start : start + group_size]
        mean = sum(group) / len(group)
        variance = sum((value - mean) ** 2 for value in group) / len(group)
        group_stds.append(math.sqrt(variance))
    mean_kl = 0.0
    if ref_model is not None:
        with torch.no_grad():
            new_lps = batched_completion_logprobs(
                model, prompts, completions, device=device
            )
            ref_lps = batched_completion_logprobs(
                ref_model, prompts, completions, device=device
            )
            kl_values: list[float] = []
            for new_lp, ref_lp in zip(new_lps, ref_lps):
                if new_lp.numel() == 0:
                    continue
                log_ratio = ref_lp.detach() - new_lp.detach()
                kl = torch.exp(log_ratio) - log_ratio - 1.0
                kl_values.append(float(kl.mean().item()))
            if kl_values:
                mean_kl = sum(kl_values) / len(kl_values)
    samples = []
    for index in range(min(len(examples), 8)):
        start = index * group_size
        group_rewards = rewards[start : start + group_size]
        samples.append(
            {
                "prompt": examples[index]["prompt"][:200],
                "gold": examples[index]["answer"],
                "completions": decoded[start : start + group_size],
                "rewards": group_rewards,
            }
        )
    return {
        "mean_reward": float(sum(rewards) / len(rewards)),
        "mean_group_std": float(
            sum(group_stds) / len(group_stds) if group_stds else 0.0
        ),
        "completion_accuracy": float(sum(rewards) / len(rewards)),
        "mean_kl_to_ref": float(mean_kl),
        "n_prompts": len(examples),
        "group_size": int(group_size),
        "samples": samples,
    }


def _run_grpo(
    base_model,
    tokenizer,
    task,
    init_steps: int = 100,
    grpo_iters: int = 30,
    prompts_per_iter: int = 4,
    group_size: int = 4,
    epochs_per_iter: int = 2,
    max_new_tokens: int = 8,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = 0.95,
    lr: float = 5e-4,
    init_lr: float = 1e-3,
    weight_decay: float = 0.0,
    clip_eps: float = 0.2,
    kl_beta: float = 0.05,
    batch_size: int = 16,
    eval_interval: int = 50,
    eval_prompts: int = 32,
    seed: int = 1337,
    device: str | torch.device = "cpu",
) -> dict:
    if grpo_iters < 1:
        raise ValueError(f"grpo_iters must be >= 1, got {grpo_iters}")
    if prompts_per_iter < 1:
        raise ValueError(
            f"prompts_per_iter must be >= 1, got {prompts_per_iter}"
        )
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    if epochs_per_iter < 1:
        raise ValueError(f"epochs_per_iter must be >= 1, got {epochs_per_iter}")
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if eval_prompts < 1:
        raise ValueError(f"eval_prompts must be >= 1, got {eval_prompts}")
    if clip_eps <= 0:
        raise ValueError(f"clip_eps must be > 0, got {clip_eps}")
    if kl_beta < 0:
        raise ValueError(f"kl_beta must be >= 0, got {kl_beta}")
    if init_steps < 0:
        raise ValueError(f"init_steps must be >= 0, got {init_steps}")

    device = torch.device(device)
    model = copy.deepcopy(base_model).to(device)
    model.eval()
    block_size = model.cfg.block_size
    train_examples = task["train"]
    eval_examples = task["eval"]
    eos_id = None
    special_to_id = getattr(tokenizer, "special_to_id", None)
    if isinstance(special_to_id, dict):
        eos_id = special_to_id.get(_EOT)

    set_seed(seed)
    apply_lora(
        model,
        r=8,
        alpha=16.0,
        dropout=0.0,
        target_modules=("qkv", "proj", "fc"),
    )
    params = lora_parameters(model)

    init_sft = None
    if init_steps > 0:
        baseline_eval = evaluate_task(
            model,
            tokenizer,
            eval_examples,
            block_size,
            device,
            max_new_tokens=max_new_tokens,
        )
        init_result = _train_supervised(
            model,
            train_examples,
            eval_examples,
            tokenizer,
            block_size,
            device,
            params,
            lr=init_lr,
            weight_decay=weight_decay,
            steps=init_steps,
            batch_size=batch_size,
            eval_interval=eval_interval,
            max_new_tokens=max_new_tokens,
            seed=seed,
            baseline_eval=baseline_eval,
            full_state=False,
        )
        init_sft = {
            "best_step": int(init_result["best_step"]),
            "accuracy": float(init_result["accuracy"]),
            "target_loss": float(init_result["target_loss"]),
            "target_perplexity": float(init_result["target_perplexity"]),
            "curve": init_result["curve"],
        }
    model.eval()

    before_name = evaluate_task(
        model,
        tokenizer,
        eval_examples,
        block_size,
        device,
        max_new_tokens=max_new_tokens,
    )
    eval_subset = eval_examples[: min(eval_prompts, len(eval_examples))]
    before_sample = _sample_reward(
        model,
        eval_subset,
        tokenizer,
        block_size,
        device,
        group_size=group_size,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_id=eos_id,
        seed=seed + 5000,
        ref_model=None,
    )

    ref_model = copy.deepcopy(model).eval()
    for param in ref_model.parameters():
        param.requires_grad = False

    set_seed(seed + 1000)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sampler = _ExampleSampler(train_examples, prompts_per_iter, seed + 2000)
    generator = torch.Generator(device=device).manual_seed(seed + 3000)
    max_updates = grpo_iters * epochs_per_iter
    total_updates = 0
    skipped_iterations = 0
    curve: list[dict] = []
    model.train()
    for iteration in range(grpo_iters):
        batch_examples = sampler.next_batch()
        prompts = [example["prompt_ids"] for example in batch_examples]
        golds = [example["answer"] for example in batch_examples]
        flat_prompts = [
            prompt for prompt in prompts for _ in range(group_size)
        ]
        flat_golds = [gold for gold in golds for _ in range(group_size)]
        completions = batched_sample_generate(
            model,
            flat_prompts,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_id=eos_id,
            block_size=block_size,
            device=device,
            generator=generator,
        )
        rewards = [
            1.0
            if tokenizer.decode(completion).strip().lower() == gold.lower()
            else 0.0
            for completion, gold in zip(completions, flat_golds)
        ]
        advantages = compute_group_advantages(rewards, group_size)
        group_stds: list[float] = []
        for start in range(0, len(rewards), group_size):
            group = rewards[start : start + group_size]
            mean = sum(group) / len(group)
            variance = sum((value - mean) ** 2 for value in group) / len(group)
            group_stds.append(math.sqrt(variance))
        nonzero_advantage = sum(
            1 for advantage in advantages if abs(advantage) > 1e-12
        )
        if nonzero_advantage == 0 or all(len(c) == 0 for c in completions):
            skipped_iterations += 1
            curve.append(
                {
                    "iter": int(iteration),
                    "mean_reward": float(sum(rewards) / len(rewards)),
                    "mean_group_std": float(
                        sum(group_stds) / len(group_stds)
                    ),
                    "nonzero_advantage_fraction": 0.0,
                    "skipped": True,
                    "loss": None,
                    "mean_kl": None,
                    "mean_ratio": None,
                    "mean_surrogate": None,
                    "clipped_fraction": None,
                }
            )
            continue
        with torch.no_grad():
            old_logprobs = [
                lp.detach()
                for lp in batched_completion_logprobs(
                    model, flat_prompts, completions, device=device
                )
            ]
            ref_logprobs = [
                lp.detach()
                for lp in batched_completion_logprobs(
                    ref_model, flat_prompts, completions, device=device
                )
            ]
        iter_losses: list[float] = []
        iter_kls: list[float] = []
        iter_ratios: list[float] = []
        iter_surrogates: list[float] = []
        iter_clipped: list[float] = []
        for _ in range(epochs_per_iter):
            step_lr = _lr_at_step(total_updates, max_updates, lr)
            for group in optimizer.param_groups:
                group["lr"] = step_lr
            total_updates += 1
            optimizer.zero_grad(set_to_none=True)
            new_logprobs = batched_completion_logprobs(
                model, flat_prompts, completions, device=device
            )
            loss, stats = grpo_loss(
                new_logprobs,
                old_logprobs,
                ref_logprobs,
                advantages,
                clip_eps=clip_eps,
                kl_beta=kl_beta,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            iter_losses.append(float(loss.detach().item()))
            iter_kls.append(float(stats["mean_kl"]))
            iter_ratios.append(float(stats["mean_ratio"]))
            iter_surrogates.append(float(stats["mean_surrogate"]))
            iter_clipped.append(float(stats["clipped_fraction"]))
        curve.append(
            {
                "iter": int(iteration),
                "mean_reward": float(sum(rewards) / len(rewards)),
                "mean_group_std": float(sum(group_stds) / len(group_stds)),
                "nonzero_advantage_fraction": float(
                    nonzero_advantage / len(advantages)
                ),
                "skipped": False,
                "loss": float(sum(iter_losses) / len(iter_losses)),
                "mean_kl": float(sum(iter_kls) / len(iter_kls)),
                "mean_ratio": float(sum(iter_ratios) / len(iter_ratios)),
                "mean_surrogate": float(
                    sum(iter_surrogates) / len(iter_surrogates)
                ),
                "clipped_fraction": float(
                    sum(iter_clipped) / len(iter_clipped)
                ),
            }
        )

    model.eval()
    after_name = evaluate_task(
        model,
        tokenizer,
        eval_examples,
        block_size,
        device,
        max_new_tokens=max_new_tokens,
    )
    after_sample = _sample_reward(
        model,
        eval_subset,
        tokenizer,
        block_size,
        device,
        group_size=group_size,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_id=eos_id,
        seed=seed + 5000,
        ref_model=ref_model,
    )

    before = {
        "name_accuracy": float(before_name["accuracy"]),
        "name_target_loss": float(before_name["target_loss"]),
        "name_target_perplexity": float(before_name["target_perplexity"]),
        "sampled_reward": float(before_sample["mean_reward"]),
        "sampled_group_std": float(before_sample["mean_group_std"]),
        "sampled_completion_accuracy": float(
            before_sample["completion_accuracy"]
        ),
        "mean_kl_to_ref": 0.0,
    }
    after = {
        "name_accuracy": float(after_name["accuracy"]),
        "name_target_loss": float(after_name["target_loss"]),
        "name_target_perplexity": float(after_name["target_perplexity"]),
        "sampled_reward": float(after_sample["mean_reward"]),
        "sampled_group_std": float(after_sample["mean_group_std"]),
        "sampled_completion_accuracy": float(
            after_sample["completion_accuracy"]
        ),
        "mean_kl_to_ref": float(after_sample["mean_kl_to_ref"]),
    }
    return {
        "config": {
            "init_steps": int(init_steps),
            "grpo_iters": int(grpo_iters),
            "prompts_per_iter": int(prompts_per_iter),
            "group_size": int(group_size),
            "epochs_per_iter": int(epochs_per_iter),
            "max_new_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "top_k": top_k,
            "top_p": top_p,
            "lr": float(lr),
            "init_lr": float(init_lr),
            "weight_decay": float(weight_decay),
            "clip_eps": float(clip_eps),
            "kl_beta": float(kl_beta),
            "batch_size": int(batch_size),
            "eval_interval": int(eval_interval),
            "eval_prompts": int(len(eval_subset)),
            "seed": int(seed),
            "device": str(device),
        },
        "init_sft": init_sft,
        "before": before,
        "after": after,
        "comparison": {
            "accuracy_delta": float(
                after["name_accuracy"] - before["name_accuracy"]
            ),
            "sampled_reward_delta": float(
                after["sampled_reward"] - before["sampled_reward"]
            ),
            "target_loss_delta": float(
                after["name_target_loss"] - before["name_target_loss"]
            ),
        },
        "updates": int(total_updates),
        "skipped_iterations": int(skipped_iterations),
        "curve": curve,
        "samples": after_sample["samples"],
    }


def run_grpo(
    base_checkpoint="checkpoints/phase2/clean/best.pt",
    tokenizer_path="data/phase2/tokenizer.json",
    cleaned_dir="data/cleaned",
    init_steps: int = 100,
    grpo_iters: int = 30,
    prompts_per_iter: int = 4,
    group_size: int = 4,
    epochs_per_iter: int = 2,
    max_new_tokens: int = 8,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = 0.95,
    lr: float = 5e-4,
    init_lr: float = 1e-3,
    weight_decay: float = 0.0,
    clip_eps: float = 0.2,
    kl_beta: float = 0.05,
    batch_size: int = 16,
    eval_interval: int = 50,
    max_train: int = 4000,
    max_eval: int = 1000,
    eval_prompts: int = 32,
    seed: int = 1337,
    device: str = "auto",
) -> dict:
    """Train a LoRA policy with GRPO on exact-match name rewards."""
    device_obj = resolve_device(device)
    set_seed(seed)
    tokenizer, base_model, task = _load_assets(
        base_checkpoint,
        tokenizer_path,
        cleaned_dir,
        device_obj,
        max_train,
        max_eval,
        seed,
    )
    return _run_grpo(
        base_model,
        tokenizer,
        task,
        init_steps=init_steps,
        grpo_iters=grpo_iters,
        prompts_per_iter=prompts_per_iter,
        group_size=group_size,
        epochs_per_iter=epochs_per_iter,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        lr=lr,
        init_lr=init_lr,
        weight_decay=weight_decay,
        clip_eps=clip_eps,
        kl_beta=kl_beta,
        batch_size=batch_size,
        eval_interval=eval_interval,
        eval_prompts=eval_prompts,
        seed=seed,
        device=device_obj,
    )


def run_post_training(
    base_checkpoint="checkpoints/phase2/clean/best.pt",
    tokenizer_path="data/phase2/tokenizer.json",
    cleaned_dir="data/cleaned",
    data_dir="data/phase2/clean",
    results_path="reports/phase9_post_training_results.json",
    full_steps: int = 300,
    lora_steps: int = 300,
    sft_steps: int = 300,
    dpo_steps: int = 100,
    grpo_init_steps: int = 100,
    grpo_iters: int = 30,
    grpo_prompts_per_iter: int = 4,
    grpo_group_size: int = 4,
    grpo_epochs: int = 2,
    grpo_max_new_tokens: int = 8,
    grpo_temperature: float = 1.0,
    grpo_top_k: int | None = None,
    grpo_top_p: float | None = 0.95,
    grpo_lr: float = 5e-4,
    grpo_init_lr: float = 1e-3,
    grpo_kl_beta: float = 0.05,
    grpo_clip_eps: float = 0.2,
    grpo_eval_prompts: int = 32,
    batch_size: int = 16,
    lr: float = 1e-3,
    dpo_lr: float = 2e-5,
    dpo_beta: float = 0.1,
    weight_decay: float = 0.0,
    eval_interval: int = 100,
    max_train: int = 4000,
    max_eval: int = 1000,
    max_new_tokens: int = 8,
    max_pairs: int = 1000,
    val_batches: int = 50,
    val_batch_size: int = 32,
    seed: int = 1337,
    device: str = "auto",
) -> dict:
    """Run full fine-tuning, LoRA baseline, DPO, and GRPO and write one report."""
    device_obj = resolve_device(device)
    set_seed(seed)
    tokenizer, base_model, task = _load_assets(
        base_checkpoint,
        tokenizer_path,
        cleaned_dir,
        device_obj,
        max_train,
        max_eval,
        seed,
    )
    full = _run_full_finetune(
        base_model,
        tokenizer,
        task,
        data_dir,
        steps=full_steps,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        eval_interval=eval_interval,
        max_new_tokens=max_new_tokens,
        val_batches=val_batches,
        val_batch_size=val_batch_size,
        seed=seed,
        device=device_obj,
    )
    lora = _run_lora_baseline(
        base_model,
        tokenizer,
        task,
        data_dir,
        steps=lora_steps,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        eval_interval=eval_interval,
        max_new_tokens=max_new_tokens,
        val_batches=val_batches,
        val_batch_size=val_batch_size,
        seed=seed,
        device=device_obj,
    )
    dpo = _run_dpo(
        base_model,
        tokenizer,
        task,
        sft_steps=sft_steps,
        dpo_steps=dpo_steps,
        batch_size=batch_size,
        lr=lr,
        dpo_lr=dpo_lr,
        beta=dpo_beta,
        weight_decay=weight_decay,
        eval_interval=eval_interval,
        max_new_tokens=max_new_tokens,
        max_pairs=max_pairs,
        seed=seed,
        device=device_obj,
    )
    grpo = _run_grpo(
        base_model,
        tokenizer,
        task,
        init_steps=grpo_init_steps,
        grpo_iters=grpo_iters,
        prompts_per_iter=grpo_prompts_per_iter,
        group_size=grpo_group_size,
        epochs_per_iter=grpo_epochs,
        max_new_tokens=grpo_max_new_tokens,
        temperature=grpo_temperature,
        top_k=grpo_top_k,
        top_p=grpo_top_p,
        lr=grpo_lr,
        init_lr=grpo_init_lr,
        weight_decay=weight_decay,
        clip_eps=grpo_clip_eps,
        kl_beta=grpo_kl_beta,
        batch_size=batch_size,
        eval_interval=eval_interval,
        eval_prompts=grpo_eval_prompts,
        seed=seed,
        device=device_obj,
    )

    stats = task["stats"]
    summary = {
        "full_finetune_name_accuracy": full["after"]["name_accuracy"],
        "full_finetune_val_loss_before": full["before"]["val_loss"],
        "full_finetune_val_loss_after": full["after"]["val_loss"],
        "full_finetune_forgetting_delta": full["forgetting"]["val_loss_delta"],
        "lora_name_accuracy": lora["after"]["name_accuracy"],
        "lora_val_loss_before": lora["before"]["val_loss"],
        "lora_val_loss_after": lora["after"]["val_loss"],
        "lora_forgetting_delta": lora["forgetting"]["val_loss_delta"],
        "dpo_sft_accuracy": dpo["sft"]["accuracy"],
        "dpo_accuracy": dpo["dpo"]["accuracy"],
        "dpo_sft_preference_accuracy": dpo["sft"]["preference_accuracy"],
        "dpo_preference_accuracy": dpo["dpo"]["preference_accuracy"],
        "dpo_win_rate_vs_sft": dpo["dpo"]["win_rate_vs_sft"],
        "dpo_margin_delta": dpo["comparison"]["margin_delta"],
        "grpo_accuracy_before": grpo["before"]["name_accuracy"],
        "grpo_accuracy_after": grpo["after"]["name_accuracy"],
        "grpo_sampled_reward_before": grpo["before"]["sampled_reward"],
        "grpo_sampled_reward_after": grpo["after"]["sampled_reward"],
        "grpo_mean_kl_to_ref": grpo["after"]["mean_kl_to_ref"],
        "grpo_skipped_iterations": grpo["skipped_iterations"],
    }
    verdict = (
        f"Full FT name accuracy {full['after']['name_accuracy']:.1%} with "
        f"forgetting delta {full['forgetting']['val_loss_delta']:+.4f} vs "
        f"LoRA {lora['after']['name_accuracy']:.1%} / "
        f"{lora['forgetting']['val_loss_delta']:+.4f}; DPO accuracy "
        f"{dpo['dpo']['accuracy']:.1%} vs SFT {dpo['sft']['accuracy']:.1%} "
        f"(win rate {dpo['dpo']['win_rate_vs_sft']:.1%}); GRPO accuracy "
        f"{grpo['before']['name_accuracy']:.1%} -> "
        f"{grpo['after']['name_accuracy']:.1%}."
    )

    results = {
        "verdict": verdict,
        "summary": summary,
        "config": {
            "base_checkpoint": str(base_checkpoint),
            "tokenizer": str(tokenizer_path),
            "cleaned_dir": str(cleaned_dir),
            "data_dir": str(data_dir),
            "full_steps": int(full_steps),
            "lora_steps": int(lora_steps),
            "sft_steps": int(sft_steps),
            "dpo_steps": int(dpo_steps),
            "grpo_init_steps": int(grpo_init_steps),
            "grpo_iters": int(grpo_iters),
            "grpo_prompts_per_iter": int(grpo_prompts_per_iter),
            "grpo_group_size": int(grpo_group_size),
            "grpo_epochs": int(grpo_epochs),
            "grpo_max_new_tokens": int(grpo_max_new_tokens),
            "grpo_temperature": float(grpo_temperature),
            "grpo_top_k": grpo_top_k,
            "grpo_top_p": grpo_top_p,
            "grpo_lr": float(grpo_lr),
            "grpo_init_lr": float(grpo_init_lr),
            "grpo_kl_beta": float(grpo_kl_beta),
            "grpo_clip_eps": float(grpo_clip_eps),
            "grpo_eval_prompts": int(grpo_eval_prompts),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "dpo_lr": float(dpo_lr),
            "dpo_beta": float(dpo_beta),
            "weight_decay": float(weight_decay),
            "eval_interval": int(eval_interval),
            "max_train": int(max_train),
            "max_eval": int(max_eval),
            "max_new_tokens": int(max_new_tokens),
            "max_pairs": int(max_pairs),
            "val_batches": int(val_batches),
            "val_batch_size": int(val_batch_size),
            "seed": int(seed),
            "device": str(device_obj),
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
        "full_finetune": full,
        "lora": lora,
        "dpo": dpo,
        "grpo": grpo,
    }

    results_file = Path(results_path)
    results_file.parent.mkdir(parents=True, exist_ok=True)
    results_file.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("Phase 9 post-training summary")
    print(
        f"full FT: name acc {full['after']['name_accuracy']:.4f}, "
        f"val loss {full['before']['val_loss']:.4f} -> "
        f"{full['after']['val_loss']:.4f} "
        f"(delta {full['forgetting']['val_loss_delta']:+.4f})"
    )
    print(
        f"LoRA:    name acc {lora['after']['name_accuracy']:.4f}, "
        f"val loss {lora['before']['val_loss']:.4f} -> "
        f"{lora['after']['val_loss']:.4f} "
        f"(delta {lora['forgetting']['val_loss_delta']:+.4f})"
    )
    print(
        f"DPO:     accuracy {dpo['sft']['accuracy']:.4f} -> "
        f"{dpo['dpo']['accuracy']:.4f}, preference acc "
        f"{dpo['sft']['preference_accuracy']:.4f} -> "
        f"{dpo['dpo']['preference_accuracy']:.4f}, win rate vs SFT "
        f"{dpo['dpo']['win_rate_vs_sft']:.4f}"
    )
    print(
        f"GRPO:    accuracy {grpo['before']['name_accuracy']:.4f} -> "
        f"{grpo['after']['name_accuracy']:.4f}, sampled reward "
        f"{grpo['before']['sampled_reward']:.4f} -> "
        f"{grpo['after']['sampled_reward']:.4f}, KL "
        f"{grpo['after']['mean_kl_to_ref']:.4f}, skipped "
        f"{grpo['skipped_iterations']}/{grpo_iters}"
    )
    print(f"results: {results_file}")
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Full fine-tuning + forgetting, DPO, and GRPO on tiny-llm."
        )
    )
    parser.add_argument(
        "--base-checkpoint", default="checkpoints/phase2/clean/best.pt"
    )
    parser.add_argument("--tokenizer", default="data/phase2/tokenizer.json")
    parser.add_argument("--cleaned-dir", default="data/cleaned")
    parser.add_argument("--data-dir", default="data/phase2/clean")
    parser.add_argument(
        "--results", default="reports/phase9_post_training_results.json"
    )
    parser.add_argument("--full-steps", type=int, default=300)
    parser.add_argument("--lora-steps", type=int, default=300)
    parser.add_argument("--sft-steps", type=int, default=300)
    parser.add_argument("--dpo-steps", type=int, default=100)
    parser.add_argument("--grpo-init-steps", type=int, default=100)
    parser.add_argument("--grpo-iters", type=int, default=30)
    parser.add_argument("--grpo-prompts-per-iter", type=int, default=4)
    parser.add_argument("--grpo-group-size", type=int, default=4)
    parser.add_argument("--grpo-epochs", type=int, default=2)
    parser.add_argument("--grpo-max-new-tokens", type=int, default=8)
    parser.add_argument("--grpo-temperature", type=float, default=1.0)
    parser.add_argument("--grpo-top-k", type=int, default=0)
    parser.add_argument("--grpo-top-p", type=float, default=0.95)
    parser.add_argument("--grpo-lr", type=float, default=5e-4)
    parser.add_argument("--grpo-init-lr", type=float, default=1e-3)
    parser.add_argument("--grpo-kl-beta", type=float, default=0.05)
    parser.add_argument("--grpo-clip-eps", type=float, default=0.2)
    parser.add_argument("--grpo-eval-prompts", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dpo-lr", type=float, default=2e-5)
    parser.add_argument("--dpo-beta", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--max-train", type=int, default=4000)
    parser.add_argument("--max-eval", type=int, default=1000)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--max-pairs", type=int, default=1000)
    parser.add_argument("--val-batches", type=int, default=50)
    parser.add_argument("--val-batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="auto")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    top_k = args.grpo_top_k if args.grpo_top_k > 0 else None
    try:
        run_post_training(
            base_checkpoint=args.base_checkpoint,
            tokenizer_path=args.tokenizer,
            cleaned_dir=args.cleaned_dir,
            data_dir=args.data_dir,
            results_path=args.results,
            full_steps=args.full_steps,
            lora_steps=args.lora_steps,
            sft_steps=args.sft_steps,
            dpo_steps=args.dpo_steps,
            grpo_init_steps=args.grpo_init_steps,
            grpo_iters=args.grpo_iters,
            grpo_prompts_per_iter=args.grpo_prompts_per_iter,
            grpo_group_size=args.grpo_group_size,
            grpo_epochs=args.grpo_epochs,
            grpo_max_new_tokens=args.grpo_max_new_tokens,
            grpo_temperature=args.grpo_temperature,
            grpo_top_k=top_k,
            grpo_top_p=args.grpo_top_p,
            grpo_lr=args.grpo_lr,
            grpo_init_lr=args.grpo_init_lr,
            grpo_kl_beta=args.grpo_kl_beta,
            grpo_clip_eps=args.grpo_clip_eps,
            grpo_eval_prompts=args.grpo_eval_prompts,
            batch_size=args.batch_size,
            lr=args.lr,
            dpo_lr=args.dpo_lr,
            dpo_beta=args.dpo_beta,
            weight_decay=args.weight_decay,
            eval_interval=args.eval_interval,
            max_train=args.max_train,
            max_eval=args.max_eval,
            max_new_tokens=args.max_new_tokens,
            max_pairs=args.max_pairs,
            val_batches=args.val_batches,
            val_batch_size=args.val_batch_size,
            seed=args.seed,
            device=args.device,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
