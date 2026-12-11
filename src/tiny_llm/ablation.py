"""Head ablation utilities for circuit analysis in tiny-llm."""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

from .evals import bootstrap_ci

_ABLATION_MODES = ("zero", "mean")


def _normalize_heads(heads: Iterable[Sequence[int]]) -> list[tuple[int, int]]:
    """Return deduplicated ``(layer, head)`` pairs in first-seen order."""
    normalized: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for pair in heads:
        layer, head = pair
        key = (int(layer), int(head))
        if key not in seen:
            seen.add(key)
            normalized.append(key)
    return normalized


def _validate_heads(
    model, heads: Iterable[Sequence[int]]
) -> list[tuple[int, int]]:
    """Validate and normalize head indices against ``model``."""
    normalized = _normalize_heads(heads)
    n_layers = len(model.blocks)
    for layer, head in normalized:
        if not 0 <= layer < n_layers:
            raise ValueError(
                f"layer index {layer} is out of range for model with "
                f"{n_layers} layers"
            )
        n_head = model.blocks[layer].attn.n_head
        if not 0 <= head < n_head:
            raise ValueError(
                f"head index {head} is out of range for layer {layer} with "
                f"{n_head} heads"
            )
    return normalized


def _make_ablated_forward(attn, heads: list[int], mode: str):
    """Build a cache-free attention forward that ablates ``heads``."""

    def forward(
        x: torch.Tensor,
        cache=None,
        layer_idx: int = 0,
        positions: torch.Tensor | None = None,
        cache_step=None,
        update_length: bool = True,
    ) -> torch.Tensor:
        if cache is not None:
            raise ValueError("ablation does not support a KV cache")
        B, T, C = x.shape
        q, k, v = attn.qkv(x).split(attn.n_embd, dim=2)
        q = q.view(B, T, attn.n_head, attn.head_dim).transpose(1, 2)
        k = k.view(B, T, attn.n_head, attn.head_dim).transpose(1, 2)
        v = v.view(B, T, attn.n_head, attn.head_dim).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(attn.head_dim))
        att = att.masked_fill(~attn.causal_mask[:T, :T], float("-inf"))
        att = F.softmax(att, dim=-1)
        att = attn.attn_dropout(att)
        y = att @ v
        for head in heads:
            if mode == "zero":
                y[:, head, :, :] = 0.0
            else:
                y[:, head, :, :] = y[:, head, :, :].mean(dim=1, keepdim=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return attn.resid_dropout(attn.proj(y))

    return forward


@contextmanager
def ablate_heads(model, heads, mode: str = "zero") -> Iterator[None]:
    """Temporarily ablate attention heads in ``model``.

    ``heads`` is an iterable of ``(layer, head)`` pairs. In ``"zero"`` mode the
    selected head outputs ``y[:, h, :, :]`` are set to zero after ``att @ v``
    and before the output projection; in ``"mean"`` mode each selected head
    output is replaced by its mean over the sequence dimension. Original
    forward methods are restored on exit, including when an exception is
    raised inside the context.
    """
    if mode not in _ABLATION_MODES:
        raise ValueError(
            f"mode must be one of {_ABLATION_MODES}, got {mode!r}"
        )
    layer_heads: dict[int, list[int]] = {}
    for layer, head in _validate_heads(model, heads):
        layer_heads.setdefault(layer, []).append(head)

    originals: list[tuple[nn.Module, bool, object]] = []
    try:
        for layer, selected in layer_heads.items():
            attn = model.blocks[layer].attn
            had_instance_forward = "forward" in attn.__dict__
            original = attn.__dict__.get("forward")
            attn.forward = _make_ablated_forward(attn, selected, mode)
            originals.append((attn, had_instance_forward, original))
        yield
    finally:
        for attn, had_instance_forward, original in reversed(originals):
            if had_instance_forward:
                attn.forward = original
            else:
                attn.__dict__.pop("forward", None)


def _as_padded_tensor(rows, device: torch.device) -> torch.Tensor:
    """Convert a 2D tensor or list of token rows to a padded long tensor."""
    if isinstance(rows, torch.Tensor):
        return rows.to(device=device, dtype=torch.long)
    sequences = [list(map(int, row)) for row in rows]
    if not sequences:
        raise ValueError("task must contain at least one sentence")
    width = max(len(row) for row in sequences)
    tensor = torch.zeros(
        (len(sequences), width), dtype=torch.long, device=device
    )
    for index, row in enumerate(sequences):
        if row:
            tensor[index, : len(row)] = torch.tensor(
                row, dtype=torch.long, device=device
            )
    return tensor


def _task_tensors(
    task: dict, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Extract validated clean/corrupt tensors and sentence lengths."""
    for key in ("clean", "corrupt", "lengths"):
        if key not in task:
            raise ValueError(f"task is missing required key {key!r}")
    lengths = [int(length) for length in task["lengths"]]
    if not lengths:
        raise ValueError("task must contain at least one sentence")
    clean = _as_padded_tensor(task["clean"], device)
    corrupt = _as_padded_tensor(task["corrupt"], device)
    if clean.shape != corrupt.shape:
        raise ValueError(
            f"clean and corrupt inputs must have the same shape, got "
            f"{tuple(clean.shape)} and {tuple(corrupt.shape)}"
        )
    if clean.shape[0] != len(lengths):
        raise ValueError(
            f"task has {clean.shape[0]} clean inputs but {len(lengths)} lengths"
        )
    width = clean.shape[1]
    for index, length in enumerate(lengths):
        if length < 0:
            raise ValueError(
                f"sentence {index} has invalid length {length}"
            )
        if 2 * length > width:
            raise ValueError(
                f"sentence {index} needs {2 * length} tokens but inputs have "
                f"width {width}"
            )
    return clean, corrupt, lengths


def _run_accuracy(
    model,
    inputs: torch.Tensor,
    lengths: list[int],
    batch_size: int,
) -> tuple[list[float], list[float]]:
    """Return per-sentence second-copy and first-copy accuracies."""
    n_sentences = inputs.shape[0]
    second_copy = [0.0] * n_sentences
    first_copy = [0.0] * n_sentences
    if inputs.shape[1] == 0:
        return second_copy, first_copy
    with torch.no_grad():
        for start in range(0, n_sentences, batch_size):
            end = min(start + batch_size, n_sentences)
            batch = inputs[start:end]
            logits, _ = model(batch[:, :-1])
            predictions = logits.argmax(dim=-1)
            for local, index in enumerate(range(start, end)):
                length = lengths[index]
                row_predictions = predictions[local]
                row_tokens = batch[local]
                if length > 0:
                    targets = torch.arange(
                        length, 2 * length, device=inputs.device
                    )
                    matches = (
                        row_predictions[targets - 1] == row_tokens[targets]
                    )
                    second_copy[index] = float(matches.float().mean().item())
                if length > 1:
                    targets = torch.arange(
                        1, length, device=inputs.device
                    )
                    matches = (
                        row_predictions[targets - 1] == row_tokens[targets]
                    )
                    first_copy[index] = float(matches.float().mean().item())
    return second_copy, first_copy


def evaluate_with_ablation(
    model,
    task: dict,
    device,
    heads,
    mode: str = "zero",
    batch_size: int = 64,
) -> dict:
    """Evaluate repeated-sentence copying with selected heads ablated.

    Runs the clean (``[s][s]``) and corrupt (``[s2][s]``) inputs from ``task``
    through ``model`` under :func:`ablate_heads` and reports top-1 accuracy on
    the second copy, the copying advantage (clean minus corrupt), first-copy
    accuracy on the clean input, and per-sentence records. The accuracy metric
    matches :func:`tiny_llm.circuits.evaluate_copying`.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    device = torch.device(device)
    clean, corrupt, lengths = _task_tensors(task, device)
    model.eval()
    with ablate_heads(model, heads, mode):
        clean_second, clean_first = _run_accuracy(
            model, clean, lengths, batch_size
        )
        corrupt_second, _ = _run_accuracy(
            model, corrupt, lengths, batch_size
        )

    n_sentences = len(lengths)
    records = [
        {
            "index": index,
            "length": int(lengths[index]),
            "clean_accuracy": float(clean_second[index]),
            "corrupt_accuracy": float(corrupt_second[index]),
            "advantage": float(clean_second[index] - corrupt_second[index]),
        }
        for index in range(n_sentences)
    ]
    clean_accuracy = sum(clean_second) / n_sentences
    corrupt_accuracy = sum(corrupt_second) / n_sentences
    return {
        "clean_accuracy": float(clean_accuracy),
        "corrupt_accuracy": float(corrupt_accuracy),
        "copying_advantage": float(clean_accuracy - corrupt_accuracy),
        "first_copy_accuracy": float(sum(clean_first) / n_sentences),
        "n_sentences": int(n_sentences),
        "records": records,
    }


def _ablation_entry(
    name: str,
    heads: list[tuple[int, int]],
    result: dict,
    baseline: dict,
    seed: int,
) -> dict:
    """Build one single or combined ablation result entry."""
    records = result["records"]
    clean = result["clean_accuracy"]
    advantage = result["copying_advantage"]
    return {
        "name": name,
        "heads": [[layer, head] for layer, head in heads],
        "clean_accuracy": clean,
        "corrupt_accuracy": result["corrupt_accuracy"],
        "copying_advantage": advantage,
        "delta_clean": clean - baseline["clean_accuracy"],
        "delta_advantage": advantage - baseline["copying_advantage"],
        "clean_ci": bootstrap_ci(
            [record["clean_accuracy"] for record in records], seed=seed
        ),
        "advantage_ci": bootstrap_ci(
            [record["advantage"] for record in records], seed=seed
        ),
    }


def run_ablation_experiment(
    model,
    task: dict,
    device,
    candidate_heads,
    control_heads=None,
    random_heads=None,
    seed: int = 1337,
    mode: str = "zero",
    batch_size: int = 64,
) -> dict:
    """Run baseline, single-head, and combined head ablations on ``task``.

    Single-head ablations cover ``candidate_heads`` followed by
    ``control_heads`` with duplicates removed. Combined ablations cover the
    candidate set, the control set (when non-empty), every head in the model,
    and a random set of ``len(candidate_heads)`` heads drawn with
    ``random.Random(seed)`` from heads outside the candidate and control sets
    (or fewer when that pool is smaller). Passing ``random_heads`` overrides
    the random sample.
    """
    candidate = _validate_heads(model, candidate_heads)
    control = _validate_heads(
        model, [] if control_heads is None else control_heads
    )
    all_heads = [
        (layer, head)
        for layer in range(len(model.blocks))
        for head in range(model.blocks[layer].attn.n_head)
    ]
    if random_heads is not None:
        random_set = _validate_heads(model, random_heads)
    else:
        excluded = set(candidate) | set(control)
        pool = [pair for pair in all_heads if pair not in excluded]
        rng = random.Random(seed)
        random_set = rng.sample(pool, min(len(candidate), len(pool)))

    baseline = evaluate_with_ablation(
        model, task, device, [], mode=mode, batch_size=batch_size
    )

    single = []
    for layer, head in _normalize_heads(candidate + control):
        result = evaluate_with_ablation(
            model,
            task,
            device,
            [(layer, head)],
            mode=mode,
            batch_size=batch_size,
        )
        single.append(
            _ablation_entry(
                f"L{layer}H{head}",
                [(layer, head)],
                result,
                baseline,
                seed,
            )
        )

    combined = [
        _ablation_entry(
            "candidate set",
            candidate,
            evaluate_with_ablation(
                model, task, device, candidate, mode=mode, batch_size=batch_size
            ),
            baseline,
            seed,
        )
    ]
    if control:
        combined.append(
            _ablation_entry(
                "control set",
                control,
                evaluate_with_ablation(
                    model,
                    task,
                    device,
                    control,
                    mode=mode,
                    batch_size=batch_size,
                ),
                baseline,
                seed,
            )
        )
    combined.append(
        _ablation_entry(
            "all heads",
            all_heads,
            evaluate_with_ablation(
                model, task, device, all_heads, mode=mode, batch_size=batch_size
            ),
            baseline,
            seed,
        )
    )
    combined.append(
        _ablation_entry(
            "random set",
            random_set,
            evaluate_with_ablation(
                model,
                task,
                device,
                random_set,
                mode=mode,
                batch_size=batch_size,
            ),
            baseline,
            seed,
        )
    )

    return {
        "baseline": baseline,
        "single": single,
        "combined": combined,
        "n_sentences": baseline["n_sentences"],
        "mode": mode,
        "candidate_heads": [[layer, head] for layer, head in candidate],
        "control_heads": [[layer, head] for layer, head in control],
    }
