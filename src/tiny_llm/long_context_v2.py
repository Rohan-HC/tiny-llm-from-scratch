"""Phase 10 long-context v2: multi-hop needles, context rot, and lost-in-the-middle.

A small RoPE GPT is trained from scratch on synthetic multi-hop relational
needle tasks embedded in TinyStories haystacks:

* 2-hop: ``The {door} door uses the {key} key. The {key} key opens the
  {chest}.`` with query ``The key for the {door} door opens the`` -> ``chest``.
* 3-hop: adds ``The {chest} is in the {room}.`` with query ``The key for the
  {door} door opens the chest in the`` -> first token of ``room``.

The model is trained across context lengths 128-512 and evaluated on:

* a context-rot curve (accuracy vs context length 128, 192, 256, 384, 512),
* lost-in-the-middle depth curves (0%, 25%, 50%, 75%, 100%) at 128, 256, 512,
* a deterministic regex pattern-retriever baseline on the same examples.

The CLI writes ``reports/phase10_long_context_results.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import ModelConfig
from .model import GPT
from .tokenizer import BPETokenizer
from .utils import resolve_device

__all__ = [
    "DEFAULT_RESULTS",
    "DOOR_COLORS",
    "KEY_NAMES",
    "CHEST_TYPES",
    "ROOM_NAMES",
    "CONTEXT_LENGTHS",
    "LITM_LENGTHS",
    "DEPTHS",
    "DEPTH_LABELS",
    "MultiHopExample",
    "MultiHopTask",
    "build_multihop_task",
    "pattern_retrieve",
    "evaluate_depth_curves",
    "train_multihop_model",
    "run_long_context_v2_eval",
    "build_parser",
    "main",
]

DEFAULT_RESULTS = "reports/phase10_long_context_results.json"
DOOR_COLORS = ("red", "blue", "green", "gold", "black", "white")
KEY_NAMES = ("alpha", "beta", "gamma", "delta", "omega", "sigma")
CHEST_TYPES = ("box", "safe", "house", "car", "tree", "ball")
ROOM_NAMES = ("garden", "attic", "cellar", "garage", "kitchen", "study")
CONTEXT_LENGTHS = (128, 192, 256, 384, 512)
LITM_LENGTHS = (128, 256, 512)
DEPTHS = (0.0, 0.25, 0.5, 0.75, 1.0)
DEPTH_LABELS = ("0%", "25%", "50%", "75%", "100%")


@dataclass
class MultiHopExample:
    """One generated multi-hop relational example."""

    hops: int
    door: str
    key: str
    chest: str
    room: str | None
    answer_word: str
    answer_token: int
    needle_texts: list[str]
    query_text: str
    needle_tokens: list[int]
    query_tokens: list[int]

    def to_dict(self) -> dict:
        return {
            "hops": int(self.hops),
            "door": self.door,
            "key": self.key,
            "chest": self.chest,
            "room": self.room,
            "answer_word": self.answer_word,
            "answer_token": int(self.answer_token),
            "needle_texts": list(self.needle_texts),
            "query_text": self.query_text,
            "needle_tokens": len(self.needle_tokens),
            "query_tokens": len(self.query_tokens),
        }


@dataclass
class MultiHopTask:
    """Task definition for one hop count and context length."""

    tokenizer: BPETokenizer
    context_tokens: int
    hops: int
    door_colors: tuple[str, ...]
    key_names: tuple[str, ...]
    chest_types: tuple[str, ...]
    room_names: tuple[str, ...]
    query_template: str

    def build_example(self, rng: random.Random) -> MultiHopExample:
        door = rng.choice(self.door_colors)
        key = rng.choice(self.key_names)
        chest = rng.choice(self.chest_types)
        room = rng.choice(self.room_names) if self.hops == 3 else None
        needle_texts = [
            f"The {door} door uses the {key} key.",
            f"The {key} key opens the {chest}.",
        ]
        if self.hops == 3:
            assert room is not None
            needle_texts.append(f"The {chest} is in the {room}.")
        query_text = self.query_template.format(door=door)
        answer_word = chest if self.hops == 2 else str(room)
        answer_ids = self.tokenizer.encode(" " + answer_word)
        if not answer_ids:
            raise ValueError(f"answer word {answer_word!r} tokenized to nothing")
        answer_token = int(answer_ids[0])
        needle_tokens = [
            int(tok)
            for tok in self.tokenizer.encode(" ".join(needle_texts))
        ]
        query_tokens = [int(tok) for tok in self.tokenizer.encode(query_text)]
        if answer_token in query_tokens:
            raise ValueError(
                f"answer token {answer_token} appears in query tokens for "
                f"{answer_word!r}"
            )
        haystack_tokens = (
            self.context_tokens - len(needle_tokens) - len(query_tokens)
        )
        if haystack_tokens < 16:
            raise ValueError(
                f"context_tokens={self.context_tokens} is too small for "
                f"{self.hops}-hop example (haystack would be {haystack_tokens})"
            )
        return MultiHopExample(
            hops=self.hops,
            door=door,
            key=key,
            chest=chest,
            room=room,
            answer_word=answer_word,
            answer_token=answer_token,
            needle_texts=needle_texts,
            query_text=query_text,
            needle_tokens=needle_tokens,
            query_tokens=query_tokens,
        )

    def haystack_tokens(self, example: MultiHopExample) -> int:
        return (
            self.context_tokens
            - len(example.needle_tokens)
            - len(example.query_tokens)
        )

    def build_context(
        self,
        haystack: list[int],
        example: MultiHopExample,
        depth: float,
    ) -> list[int]:
        if not 0.0 <= float(depth) <= 1.0:
            raise ValueError(f"depth must be in [0, 1], got {depth}")
        expected = self.haystack_tokens(example)
        if len(haystack) != expected:
            raise ValueError(
                f"haystack must have {expected} tokens, got {len(haystack)}"
            )
        position = int(round(float(depth) * expected))
        context = (
            list(haystack[:position])
            + list(example.needle_tokens)
            + list(haystack[position:])
            + list(example.query_tokens)
        )
        if len(context) != self.context_tokens:
            raise ValueError(
                f"context length {len(context)} != {self.context_tokens}"
            )
        return context


def build_multihop_task(
    tokenizer: BPETokenizer,
    context_tokens: int = 224,
    hops: int = 2,
    door_colors: tuple[str, ...] = DOOR_COLORS,
    key_names: tuple[str, ...] = KEY_NAMES,
    chest_types: tuple[str, ...] = CHEST_TYPES,
    room_names: tuple[str, ...] = ROOM_NAMES,
) -> MultiHopTask:
    """Validate candidate words and build a multi-hop task definition."""
    if hops not in (2, 3):
        raise ValueError(f"hops must be 2 or 3, got {hops}")
    if context_tokens < 64:
        raise ValueError(f"context_tokens must be >= 64, got {context_tokens}")
    filtered_chests: list[str] = []
    for word in chest_types:
        ids = tokenizer.encode(" " + word)
        if len(ids) == 1:
            filtered_chests.append(word)
    if len(filtered_chests) < 4:
        raise ValueError(
            "need at least 4 single-token chest types, found "
            f"{filtered_chests}"
        )
    common_query_tokens = set(
        int(tok)
        for tok in tokenizer.encode(
            "The key for the door opens the chest in the"
        )
    )
    filtered_rooms: list[str] = []
    seen_first: set[int] = set()
    for word in room_names:
        ids = tokenizer.encode(" " + word)
        if not ids:
            continue
        first = int(ids[0])
        if first in common_query_tokens or first in seen_first:
            continue
        filtered_rooms.append(word)
        seen_first.add(first)
    if len(filtered_rooms) < 4:
        raise ValueError(
            "need at least 4 room names with distinct first tokens, found "
            f"{filtered_rooms}"
        )
    if len(door_colors) < 4 or len(key_names) < 4:
        raise ValueError("need at least 4 door colors and 4 key names")
    query_template = (
        "The key for the {door} door opens the"
        if hops == 2
        else "The key for the {door} door opens the chest in the"
    )
    return MultiHopTask(
        tokenizer=tokenizer,
        context_tokens=int(context_tokens),
        hops=int(hops),
        door_colors=tuple(door_colors),
        key_names=tuple(key_names),
        chest_types=tuple(filtered_chests),
        room_names=tuple(filtered_rooms),
        query_template=query_template,
    )


def pattern_retrieve(
    context_tokens: list[int],
    tokenizer: BPETokenizer,
    hops: int,
) -> dict:
    """Deterministic regex retriever over the decoded context."""
    text = tokenizer.decode([int(tok) for tok in context_tokens])
    query_match = re.search(r"The key for the (.+?) door opens the", text)
    if query_match is None:
        return {"ok": False, "reason": "query not found"}
    door = query_match.group(1).strip()
    hop1 = re.search(
        rf"The {re.escape(door)} door uses the (.+?) key\.", text
    )
    if hop1 is None:
        return {"ok": False, "reason": "hop1 not found"}
    key = hop1.group(1).strip()
    hop2 = re.search(rf"The {re.escape(key)} key opens the (.+?)\.", text)
    if hop2 is None:
        return {"ok": False, "reason": "hop2 not found"}
    chest = hop2.group(1).strip()
    room = None
    if hops == 3:
        hop3 = re.search(rf"The {re.escape(chest)} is in the (.+?)\.", text)
        if hop3 is None:
            return {"ok": False, "reason": "hop3 not found"}
        room = hop3.group(1).strip()
        answer_word = room
    else:
        answer_word = chest
    answer_ids = tokenizer.encode(" " + answer_word)
    if not answer_ids:
        return {"ok": False, "reason": "answer tokenized to nothing"}
    return {
        "ok": True,
        "door": door,
        "key": key,
        "chest": chest,
        "room": room,
        "answer_word": answer_word,
        "answer_token": int(answer_ids[0]),
    }


class _TokenStream:
    """Memory-mapped uint16 token stream with deterministic window sampling."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"token file not found: {self.path}")
        self.data = np.memmap(self.path, dtype=np.uint16, mode="r")

    def __len__(self) -> int:
        return len(self.data)

    def sample_windows(
        self, count: int, length: int, generator: torch.Generator
    ) -> list[list[int]]:
        max_start = len(self.data) - length
        if max_start < 1:
            raise ValueError(
                f"{self.path} has {len(self.data)} tokens, need at least "
                f"{length + 1}"
            )
        starts = torch.randint(
            0, max_start, (int(count),), generator=generator
        ).tolist()
        offsets = np.arange(int(length), dtype=np.int64)
        windows: list[list[int]] = []
        for start in starts:
            idx = int(start) + offsets
            windows.append([int(v) for v in self.data[idx]])
        return windows


def _sample_training_batch(
    tasks_by_hops: dict[int, MultiHopTask],
    train_stream: _TokenStream,
    batch_size: int,
    context_tokens: int,
    rng: random.Random,
    generator: torch.Generator,
    hop_prob: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x_rows: list[list[int]] = []
    y_rows: list[list[int]] = []
    answers: list[int] = []
    hop_labels: list[int] = []
    for _ in range(int(batch_size)):
        hops = 3 if rng.random() < float(hop_prob) else 2
        task = tasks_by_hops[hops]
        example = task.build_example(rng)
        haystack_len = task.haystack_tokens(example)
        haystack = train_stream.sample_windows(
            1, haystack_len, generator
        )[0]
        depth = rng.random()
        context = task.build_context(haystack, example, depth)
        full = context + [example.answer_token]
        x_rows.append(full[:-1])
        y_rows.append(full[1:])
        answers.append(example.answer_token)
        hop_labels.append(hops)
    x = torch.tensor(x_rows, dtype=torch.long, device=device)
    y = torch.tensor(y_rows, dtype=torch.long, device=device)
    answer_tensor = torch.tensor(answers, dtype=torch.long, device=device)
    hop_tensor = torch.tensor(hop_labels, dtype=torch.long, device=device)
    if x.shape[1] != int(context_tokens):
        raise ValueError(
            f"batch context length {x.shape[1]} != {context_tokens}"
        )
    return x, y, answer_tensor, hop_tensor


def _lr_at(
    step: int, max_steps: int, learning_rate: float, min_lr: float, warmup: int
) -> float:
    if warmup > 0 and step < warmup:
        return learning_rate * (step + 1) / warmup
    if max_steps <= warmup:
        return min_lr
    progress = (step - warmup) / max(1, max_steps - warmup)
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (learning_rate - min_lr) * (
        1.0 + math.cos(math.pi * progress)
    )


def train_multihop_model(
    cfg: ModelConfig,
    tasks_by_length: dict[int, dict[int, MultiHopTask]],
    train_stream: _TokenStream,
    *,
    train_lengths: tuple[int, ...],
    steps: int = 2000,
    batch_size: int = 8,
    learning_rate: float = 3e-3,
    min_lr: float = 3e-4,
    warmup_steps: int = 50,
    weight_decay: float = 0.1,
    grad_clip: float = 1.0,
    answer_loss_weight: float = 16.0,
    hop_prob: float = 0.5,
    seed: int = 1337,
    device: str | torch.device = "cpu",
    log_interval: int = 100,
) -> tuple[GPT, dict]:
    """Train one RoPE model on mixed 2-hop/3-hop examples across lengths."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if not train_lengths:
        raise ValueError("train_lengths must not be empty")
    device = torch.device(device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = GPT(cfg).to(device)
    decay_params = [
        p for p in model.parameters() if p.requires_grad and p.dim() >= 2
    ]
    nodecay_params = [
        p for p in model.parameters() if p.requires_grad and p.dim() < 2
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=learning_rate,
        betas=(0.9, 0.95),
    )
    rng = random.Random(int(seed) + 17)
    generator = torch.Generator().manual_seed(int(seed) + 100)
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    history: list[dict] = []
    t_start = time.perf_counter()
    model.train()
    for step in range(int(steps)):
        length = int(train_lengths[step % len(train_lengths)])
        tasks_by_hops = tasks_by_length[length]
        lr = _lr_at(step, steps, learning_rate, min_lr, warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        x, y, answers, hop_labels = _sample_training_batch(
            tasks_by_hops,
            train_stream,
            batch_size,
            length,
            rng,
            generator,
            hop_prob,
            device,
        )
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=use_amp
        ):
            logits, _ = model(x)
            lm_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1)
            )
            answer_loss = F.cross_entropy(
                logits[:, -1, :].float(), answers
            )
            loss = lm_loss + answer_loss_weight * answer_loss
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        step_num = step + 1
        if log_interval > 0 and (
            step_num % int(log_interval) == 0 or step_num == int(steps)
        ):
            entry = {
                "step": step_num,
                "context_tokens": length,
                "loss": float(loss.detach().item()),
                "lm_loss": float(lm_loss.detach().item()),
                "answer_loss": float(answer_loss.detach().item()),
                "lr": lr,
                "elapsed_s": float(time.perf_counter() - t_start),
            }
            history.append(entry)
            print(
                f"  step {step_num:4d}/{steps} | len {length:3d} | "
                f"loss {entry['loss']:.4f} | lm {entry['lm_loss']:.4f} | "
                f"answer {entry['answer_loss']:.4f} | "
                f"{entry['elapsed_s']:.1f}s"
            )
    model.eval()
    return model, {
        "steps": int(steps),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "min_lr": float(min_lr),
        "warmup_steps": int(warmup_steps),
        "answer_loss_weight": float(answer_loss_weight),
        "hop_prob": float(hop_prob),
        "train_lengths": [int(length) for length in train_lengths],
        "seed": int(seed),
        "device": str(device),
        "amp_bf16": bool(use_amp),
        "elapsed_s": float(time.perf_counter() - t_start),
        "history": history,
    }


def _build_eval_examples(
    task: MultiHopTask, num_examples: int, seed: int
) -> list[MultiHopExample]:
    rng = random.Random(int(seed))
    return [task.build_example(rng) for _ in range(int(num_examples))]


def _build_eval_haystacks(
    task: MultiHopTask,
    examples: list[MultiHopExample],
    val_stream: _TokenStream,
    seed: int,
) -> list[list[int]]:
    generator = torch.Generator().manual_seed(int(seed) + 7)
    haystacks: list[list[int]] = []
    for example in examples:
        haystack_len = task.haystack_tokens(example)
        haystacks.append(
            val_stream.sample_windows(1, haystack_len, generator)[0]
        )
    return haystacks


@torch.no_grad()
def evaluate_depth_curves(
    model: GPT,
    task: MultiHopTask,
    examples: list[MultiHopExample],
    haystacks: list[list[int]],
    depths: tuple[float, ...] = DEPTHS,
    batch_size: int = 16,
    device: str | torch.device = "cpu",
) -> dict:
    """Measure top-1, top-5, answer probability, and MRR at each depth."""
    if not examples:
        raise ValueError("examples must not be empty")
    if len(examples) != len(haystacks):
        raise ValueError("examples and haystacks must have the same length")
    device = torch.device(device)
    model.eval()
    answers = torch.tensor(
        [example.answer_token for example in examples],
        dtype=torch.long,
        device=device,
    )
    results: dict[str, dict] = {}
    for depth, label in zip(depths, DEPTH_LABELS):
        contexts = [
            task.build_context(haystack, example, depth)
            for haystack, example in zip(haystacks, examples)
        ]
        correct = 0
        top5 = 0
        prob_sum = 0.0
        rr_sum = 0.0
        total = 0
        for start in range(0, len(contexts), int(batch_size)):
            batch = torch.tensor(
                contexts[start : start + int(batch_size)],
                dtype=torch.long,
                device=device,
            )
            batch_answers = answers[start : start + int(batch_size)]
            logits, _ = model(batch)
            last = logits[:, -1, :].float()
            probs = F.softmax(last, dim=-1)
            pred = last.argmax(dim=-1)
            correct += int((pred == batch_answers).sum().item())
            top5_idx = last.topk(5, dim=-1).indices
            top5 += int(
                (top5_idx == batch_answers[:, None]).any(dim=-1).sum().item()
            )
            prob_sum += float(
                probs.gather(1, batch_answers[:, None]).squeeze(1).sum().item()
            )
            ranks = (
                (last > last.gather(1, batch_answers[:, None])).sum(dim=-1) + 1
            )
            rr_sum += float((1.0 / ranks.float()).sum().item())
            total += batch.shape[0]
        results[label] = {
            "depth": float(depth),
            "n": int(total),
            "accuracy": correct / max(1, total),
            "top5_accuracy": top5 / max(1, total),
            "mean_answer_prob": prob_sum / max(1, total),
            "mrr": rr_sum / max(1, total),
        }
    return results


def _summarize_depth_curve(curve: dict[str, dict]) -> dict:
    accs = {label: curve[label]["accuracy"] for label in DEPTH_LABELS}
    edge = 0.5 * (accs["0%"] + accs["100%"])
    middle = accs["50%"]
    best = max(DEPTH_LABELS, key=lambda label: accs[label])
    worst = min(DEPTH_LABELS, key=lambda label: accs[label])
    return {
        "mean_accuracy": sum(accs.values()) / len(accs),
        "edge_accuracy": float(edge),
        "middle_accuracy": float(middle),
        "middle_minus_edges": float(middle - edge),
        "best_depth": best,
        "best_accuracy": float(accs[best]),
        "worst_depth": worst,
        "worst_accuracy": float(accs[worst]),
    }


def _combine_curves(
    curve_a: dict[str, dict], curve_b: dict[str, dict]
) -> dict[str, dict]:
    combined: dict[str, dict] = {}
    for label in DEPTH_LABELS:
        row_a = curve_a[label]
        row_b = curve_b[label]
        combined[label] = {
            "depth": row_a["depth"],
            "n": row_a["n"] + row_b["n"],
            "accuracy": 0.5 * (row_a["accuracy"] + row_b["accuracy"]),
            "top5_accuracy": 0.5
            * (row_a["top5_accuracy"] + row_b["top5_accuracy"]),
            "mean_answer_prob": 0.5
            * (row_a["mean_answer_prob"] + row_b["mean_answer_prob"]),
            "mrr": 0.5 * (row_a["mrr"] + row_b["mrr"]),
        }
    return combined


def _pattern_accuracy(
    task: MultiHopTask,
    examples: list[MultiHopExample],
    haystacks: list[list[int]],
    depths: tuple[float, ...] = DEPTHS,
) -> dict:
    correct = 0
    total = 0
    for depth in depths:
        for haystack, example in zip(haystacks, examples):
            context = task.build_context(haystack, example, depth)
            retrieved = pattern_retrieve(context, task.tokenizer, task.hops)
            total += 1
            if (
                retrieved.get("ok")
                and int(retrieved["answer_token"]) == example.answer_token
            ):
                correct += 1
    return {
        "n": int(total),
        "accuracy": correct / max(1, total),
    }


def run_long_context_v2_eval(
    data_dir: str | Path = "data/phase2/clean",
    tokenizer_path: str | Path | None = None,
    results_path: str | Path = DEFAULT_RESULTS,
    *,
    steps: int = 2000,
    batch_size: int = 8,
    learning_rate: float = 3e-3,
    eval_examples: int = 12,
    answer_loss_weight: float = 16.0,
    hop_prob: float = 0.5,
    context_lengths: tuple[int, ...] = CONTEXT_LENGTHS,
    litm_lengths: tuple[int, ...] = LITM_LENGTHS,
    n_layer: int = 6,
    n_head: int = 4,
    n_embd: int = 128,
    block_size: int = 512,
    seed: int = 1337,
    device: str = "auto",
    log_interval: int = 100,
) -> dict:
    """Train the multi-hop model, evaluate context rot/LITM, write JSON."""
    data_dir = Path(data_dir)
    tokenizer_path = (
        Path(tokenizer_path)
        if tokenizer_path is not None
        else data_dir / "tokenizer.json"
    )
    results_path = Path(results_path)
    context_lengths = tuple(sorted(int(length) for length in context_lengths))
    litm_lengths = tuple(sorted(int(length) for length in litm_lengths))
    report: dict = {
        "verdict": "",
        "summary": {},
        "config": {
            "data_dir": str(data_dir),
            "tokenizer": str(tokenizer_path),
            "steps": int(steps),
            "batch_size": int(batch_size),
            "learning_rate": float(learning_rate),
            "eval_examples": int(eval_examples),
            "answer_loss_weight": float(answer_loss_weight),
            "hop_prob": float(hop_prob),
            "context_lengths": list(context_lengths),
            "litm_lengths": list(litm_lengths),
            "n_layer": int(n_layer),
            "n_head": int(n_head),
            "n_embd": int(n_embd),
            "block_size": int(block_size),
            "seed": int(seed),
            "device": str(device),
        },
    }
    if not context_lengths:
        raise ValueError("context_lengths must not be empty")
    if not litm_lengths:
        raise ValueError("litm_lengths must not be empty")
    if any(length > int(block_size) for length in context_lengths):
        raise ValueError(
            f"context_lengths {context_lengths} must be <= block_size {block_size}"
        )
    missing_litm = [length for length in litm_lengths if length not in context_lengths]
    if missing_litm:
        raise ValueError(
            f"litm_lengths {missing_litm} must be a subset of context_lengths "
            f"{context_lengths}"
        )
    train_path = data_dir / "train.bin"
    val_path = data_dir / "val.bin"
    missing = [
        str(path)
        for path in (train_path, val_path, tokenizer_path)
        if not path.exists()
    ]
    if missing:
        report["blocked"] = True
        report["blocker"] = (
            f"missing required data file(s): {', '.join(missing)}"
        )
        report["verdict"] = "blocked: missing data files"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_path.write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        return report

    tokenizer = BPETokenizer.load(tokenizer_path)
    train_stream = _TokenStream(train_path)
    val_stream = _TokenStream(val_path)
    tasks_by_length: dict[int, dict[int, MultiHopTask]] = {}
    for length in context_lengths:
        tasks_by_length[length] = {
            2: build_multihop_task(tokenizer, context_tokens=length, hops=2),
            3: build_multihop_task(tokenizer, context_tokens=length, hops=3),
        }
    resolved_device = resolve_device(device)
    report["config"]["resolved_device"] = str(resolved_device)
    sample_task = tasks_by_length[context_lengths[0]][2]
    report["task"] = {
        "door_colors": list(sample_task.door_colors),
        "key_names": list(sample_task.key_names),
        "chest_types": list(sample_task.chest_types),
        "room_names": list(sample_task.room_names),
        "templates": {
            "hop1": "The {door} door uses the {key} key.",
            "hop2": "The {key} key opens the {chest}.",
            "hop3": "The {chest} is in the {room}.",
            "query_2hop": "The key for the {door} door opens the",
            "query_3hop": (
                "The key for the {door} door opens the chest in the"
            ),
        },
        "context_lengths": list(context_lengths),
        "litm_lengths": list(litm_lengths),
        "depths": list(DEPTHS),
        "depth_labels": list(DEPTH_LABELS),
        "eval_examples": int(eval_examples),
        "eval_source": str(val_path),
        "training_haystack_source": str(train_path),
        "training_recipe": (
            "mixed 2-hop/3-hop examples across context lengths; loss = LM CE "
            f"+ {answer_loss_weight} * answer-token CE at the final query "
            "position"
        ),
    }
    cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=int(block_size),
        n_layer=int(n_layer),
        n_head=int(n_head),
        n_embd=int(n_embd),
        dropout=0.0,
        tie_weights=True,
        pos_encoding="rope",
    )
    try:
        print(
            f"training multi-hop RoPE model ({steps} steps, batch "
            f"{batch_size}, lengths {list(context_lengths)})..."
        )
        model, train_info = train_multihop_model(
            cfg,
            tasks_by_length,
            train_stream,
            train_lengths=context_lengths,
            steps=int(steps),
            batch_size=int(batch_size),
            learning_rate=float(learning_rate),
            answer_loss_weight=float(answer_loss_weight),
            hop_prob=float(hop_prob),
            seed=int(seed),
            device=resolved_device,
            log_interval=int(log_interval),
        )
    except torch.cuda.OutOfMemoryError as exc:
        torch.cuda.empty_cache()
        report["blocked"] = True
        report["blocker"] = f"CUDA out of memory: {exc}"
        report["verdict"] = "blocked: CUDA out of memory"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_path.write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        return report

    context_rot_by_length: dict[str, dict] = {}
    litm_by_length: dict[str, dict] = {}
    pattern_by_length: dict[str, dict] = {}
    for length in context_lengths:
        length_key = str(length)
        context_rot_by_length[length_key] = {}
        pattern_by_length[length_key] = {}
        curves_for_length: dict[int, dict] = {}
        for hops in (2, 3):
            task = tasks_by_length[length][hops]
            examples = _build_eval_examples(
                task, eval_examples, seed + length * 10 + hops
            )
            haystacks = _build_eval_haystacks(
                task, examples, val_stream, seed + length * 10 + hops
            )
            curve = evaluate_depth_curves(
                model,
                task,
                examples,
                haystacks,
                depths=DEPTHS,
                batch_size=min(16, max(1, eval_examples)),
                device=resolved_device,
            )
            curves_for_length[hops] = curve
            summary_curve = _summarize_depth_curve(curve)
            pattern = _pattern_accuracy(task, examples, haystacks, DEPTHS)
            context_rot_by_length[length_key][f"{hops}hop"] = {
                "mean_accuracy": summary_curve["mean_accuracy"],
                "depth_curves": curve,
                "summary": summary_curve,
            }
            pattern_by_length[length_key][f"{hops}hop"] = pattern
            print(
                f"  len {length:3d} {hops}-hop: model "
                f"{summary_curve['mean_accuracy']:.3f}, pattern "
                f"{pattern['accuracy']:.3f}"
            )
        overall_mean = 0.5 * (
            context_rot_by_length[length_key]["2hop"]["mean_accuracy"]
            + context_rot_by_length[length_key]["3hop"]["mean_accuracy"]
        )
        context_rot_by_length[length_key]["overall_mean_accuracy"] = (
            overall_mean
        )
        if length in litm_lengths:
            combined_curve = _combine_curves(
                curves_for_length[2], curves_for_length[3]
            )
            litm_by_length[length_key] = {
                "2hop": {
                    "depth_curves": curves_for_length[2],
                    "summary": _summarize_depth_curve(curves_for_length[2]),
                },
                "3hop": {
                    "depth_curves": curves_for_length[3],
                    "summary": _summarize_depth_curve(curves_for_length[3]),
                },
                "overall": {
                    "depth_curves": combined_curve,
                    "summary": _summarize_depth_curve(combined_curve),
                },
            }

    context_rot_curve = [
        {
            "length": int(length),
            "overall_mean_accuracy": context_rot_by_length[str(length)][
                "overall_mean_accuracy"
            ],
            "2hop_mean_accuracy": context_rot_by_length[str(length)]["2hop"][
                "mean_accuracy"
            ],
            "3hop_mean_accuracy": context_rot_by_length[str(length)]["3hop"][
                "mean_accuracy"
            ],
        }
        for length in context_lengths
    ]
    first_length = context_lengths[0]
    last_length = context_lengths[-1]
    first_accuracy = context_rot_by_length[str(first_length)][
        "overall_mean_accuracy"
    ]
    last_accuracy = context_rot_by_length[str(last_length)][
        "overall_mean_accuracy"
    ]
    model_2hop_mean = sum(
        context_rot_by_length[str(length)]["2hop"]["mean_accuracy"]
        for length in context_lengths
    ) / len(context_lengths)
    model_3hop_mean = sum(
        context_rot_by_length[str(length)]["3hop"]["mean_accuracy"]
        for length in context_lengths
    ) / len(context_lengths)
    pattern_2hop_mean = sum(
        pattern_by_length[str(length)]["2hop"]["accuracy"]
        for length in context_lengths
    ) / len(context_lengths)
    pattern_3hop_mean = sum(
        pattern_by_length[str(length)]["3hop"]["accuracy"]
        for length in context_lengths
    ) / len(context_lengths)
    summary = {
        "model_2hop_mean_accuracy": float(model_2hop_mean),
        "model_3hop_mean_accuracy": float(model_3hop_mean),
        "model_overall_mean_accuracy": float(
            0.5 * (model_2hop_mean + model_3hop_mean)
        ),
        "pattern_2hop_mean_accuracy": float(pattern_2hop_mean),
        "pattern_3hop_mean_accuracy": float(pattern_3hop_mean),
        "context_rot_first_length": int(first_length),
        "context_rot_last_length": int(last_length),
        "context_rot_first_accuracy": float(first_accuracy),
        "context_rot_last_accuracy": float(last_accuracy),
        "context_rot_drop": float(first_accuracy - last_accuracy),
        "chance_accuracy": float(1.0 / len(sample_task.chest_types)),
        "steps": int(steps),
        "eval_examples": int(eval_examples),
        "context_lengths": [int(length) for length in context_lengths],
        "litm_lengths": [int(length) for length in litm_lengths],
    }
    if 128 in context_lengths:
        summary["context_rot_128_overall"] = context_rot_by_length["128"][
            "overall_mean_accuracy"
        ]
    if 512 in context_lengths:
        summary["context_rot_512_overall"] = context_rot_by_length["512"][
            "overall_mean_accuracy"
        ]
    for length in litm_lengths:
        summary[f"lost_in_middle_{length}_middle_minus_edges"] = (
            litm_by_length[str(length)]["overall"]["summary"][
                "middle_minus_edges"
            ]
        )
    report["model"] = {
        "config": cfg.__dict__,
        "params": int(model.num_params()),
        "non_embedding_params": int(model.num_params(non_embedding=True)),
    }
    report["training"] = train_info
    report["context_rot"] = {
        "lengths": [int(length) for length in context_lengths],
        "depths": list(DEPTHS),
        "depth_labels": list(DEPTH_LABELS),
        "by_length": context_rot_by_length,
        "overall_curve": context_rot_curve,
        "drop_first_to_last": float(first_accuracy - last_accuracy),
    }
    report["lost_in_the_middle"] = {
        "lengths": [int(length) for length in litm_lengths],
        "depths": list(DEPTHS),
        "depth_labels": list(DEPTH_LABELS),
        "by_length": litm_by_length,
    }
    report["pattern_baseline"] = {
        "by_length": pattern_by_length,
        "2hop_mean_accuracy": float(pattern_2hop_mean),
        "3hop_mean_accuracy": float(pattern_3hop_mean),
    }
    report["summary"] = summary
    report["caveats"] = [
        "The model is a 6-layer 128-dim GPT trained from scratch on synthetic multi-hop templates; it is a small-scale probe, not a frontier long-context model.",
        "Haystacks come from the TinyStories validation split; needles are inserted as a contiguous block at the chosen depth.",
        "The pattern baseline is a regex retriever over decoded context text and is an oracle-like upper bound for these templates, not a neural baseline.",
        "Context-rot accuracy averages the five depth curves for each length; lost-in-the-middle uses the same depth curves at 128, 256, and 512 tokens.",
    ]
    verdict = (
        f"Multi-hop long-context: model 2-hop {model_2hop_mean:.3f} / "
        f"3-hop {model_3hop_mean:.3f} vs pattern {pattern_2hop_mean:.3f}/"
        f"{pattern_3hop_mean:.3f}; context-rot {first_length}->{last_length} "
        f"{first_accuracy:.3f}->{last_accuracy:.3f} "
        f"(drop {first_accuracy - last_accuracy:+.3f}); LITM middle-minus-edges "
        + ", ".join(
            f"{length}:{litm_by_length[str(length)]['overall']['summary']['middle_minus_edges']:+.3f}"
            for length in litm_lengths
        )
    )
    report["verdict"] = verdict
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train a small RoPE model on multi-hop needle tasks and evaluate "
            "context rot and lost-in-the-middle."
        )
    )
    parser.add_argument("--data-dir", default="data/phase2/clean")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--eval-examples", type=int, default=12)
    parser.add_argument("--answer-loss-weight", type=float, default=16.0)
    parser.add_argument("--hop-prob", type=float, default=0.5)
    parser.add_argument(
        "--context-lengths", default="128,192,256,384,512"
    )
    parser.add_argument("--litm-lengths", default="128,256,512")
    parser.add_argument("--n-layer", type=int, default=6)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-embd", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--log-interval", type=int, default=100)
    return parser


def _parse_lengths(text: str) -> tuple[int, ...]:
    values = [part.strip() for part in str(text).split(",") if part.strip()]
    if not values:
        raise ValueError("length list must not be empty")
    return tuple(int(value) for value in values)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run_long_context_v2_eval(
            data_dir=args.data_dir,
            tokenizer_path=args.tokenizer,
            results_path=args.results,
            steps=args.steps,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            eval_examples=args.eval_examples,
            answer_loss_weight=args.answer_loss_weight,
            hop_prob=args.hop_prob,
            context_lengths=_parse_lengths(args.context_lengths),
            litm_lengths=_parse_lengths(args.litm_lengths),
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            block_size=args.block_size,
            seed=args.seed,
            device=args.device,
            log_interval=args.log_interval,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    print(report["verdict"])
    print(f"results: {args.results}")
    return 0 if not report.get("blocked") else 1


if __name__ == "__main__":
    raise SystemExit(main())
