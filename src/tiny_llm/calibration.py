"""Calibration metrics (ECE/MCE) for language-model predictions."""

from __future__ import annotations

import bisect
import math
import numbers
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import BinaryDataset
from .finetune import batched_greedy_generate


def _validate_positive_int(name: str, value) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Integral)
        or int(value) < 1
    ):
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    return int(value)


def _validate_nonnegative_int(name: str, value) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Integral)
        or int(value) < 0
    ):
        raise ValueError(f"{name} must be an integer >= 0, got {value!r}")
    return int(value)


def _coerce_correct(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        raise ValueError(f"correct must be bool or 0/1, got {value!r}")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"correct must be bool or 0/1, got {value!r}") from exc
    if numeric not in (0.0, 1.0):
        raise ValueError(f"correct must be bool or 0/1, got {value!r}")
    return bool(numeric)


def expected_calibration_error(
    confidences: Sequence[float],
    correct: Sequence[bool | int],
    n_bins: int = 10,
) -> dict:
    """Compute expected and maximum calibration error over equal-width bins.

    Bins are equal-width over ``[0, 1]``: bin ``i`` covers
    ``[i / n_bins, (i + 1) / n_bins)`` and the last bin also includes ``1.0``.
    ``ece`` is the count-weighted mean absolute gap between bin accuracy and
    bin confidence; ``mce`` is the largest gap among non-empty bins. Empty
    bins report ``count=0`` and zero accuracy, confidence, and gap.
    """
    n_bins = _validate_positive_int("n_bins", n_bins)
    try:
        conf_values = list(confidences)
        correct_values = list(correct)
    except TypeError as exc:
        raise ValueError("confidences and correct must be sequences") from exc
    if len(conf_values) != len(correct_values):
        raise ValueError(
            "confidences and correct must have the same length, got "
            f"{len(conf_values)} and {len(correct_values)}"
        )
    if not conf_values:
        raise ValueError("confidences must not be empty")

    parsed_confidences: list[float] = []
    for value in conf_values:
        if isinstance(value, str):
            raise ValueError(f"confidence must be a number, got {value!r}")
        try:
            confidence = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"confidence must be a number, got {value!r}"
            ) from exc
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {confidence}")
        parsed_confidences.append(confidence)
    parsed_correct = [_coerce_correct(value) for value in correct_values]

    edges = [i / n_bins for i in range(n_bins + 1)]
    counts = [0] * n_bins
    correct_sums = [0.0] * n_bins
    confidence_sums = [0.0] * n_bins
    for confidence, is_correct in zip(parsed_confidences, parsed_correct):
        idx = bisect.bisect_right(edges, confidence) - 1
        idx = min(max(idx, 0), n_bins - 1)
        counts[idx] += 1
        correct_sums[idx] += 1.0 if is_correct else 0.0
        confidence_sums[idx] += confidence

    n = len(parsed_confidences)
    bins: list[dict] = []
    ece = 0.0
    mce = 0.0
    for i in range(n_bins):
        count = counts[i]
        if count > 0:
            accuracy = correct_sums[i] / count
            confidence = confidence_sums[i] / count
            gap = abs(accuracy - confidence)
            ece += (count / n) * gap
            mce = max(mce, gap)
        else:
            accuracy = 0.0
            confidence = 0.0
            gap = 0.0
        bins.append(
            {
                "lo": i / n_bins,
                "hi": (i + 1) / n_bins,
                "count": count,
                "accuracy": float(accuracy),
                "confidence": float(confidence),
                "gap": float(gap),
            }
        )
    return {
        "ece": float(ece),
        "mce": float(mce),
        "n": n,
        "n_bins": n_bins,
        "mean_confidence": float(sum(parsed_confidences) / n),
        "accuracy": float(sum(parsed_correct) / n),
        "bins": bins,
    }


def next_token_calibration(
    model,
    data_dir: str | Path,
    device: torch.device | str,
    block_size: int | None = None,
    batch_size: int = 32,
    max_batches: int = 20,
    max_tokens: int = 50000,
    seed: int = 1337,
    n_bins: int = 10,
) -> dict:
    """Measure next-token calibration and NLL on a validation token stream.

    Batches are drawn deterministically from ``<data_dir>/val.bin`` with a
    seeded ``torch.Generator``. If more than ``max_tokens`` tokens are
    collected, only the first ``max_tokens`` (in flattened batch order) are
    kept and used for every metric, including NLL; processing stops once the
    cap is reached. ``nll`` is the token-weighted mean cross-entropy in nats.
    """
    batch_size = _validate_positive_int("batch_size", batch_size)
    max_batches = _validate_positive_int("max_batches", max_batches)
    max_tokens = _validate_positive_int("max_tokens", max_tokens)
    n_bins = _validate_positive_int("n_bins", n_bins)
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    seed = int(seed)

    if block_size is None:
        cfg = getattr(model, "cfg", None)
        if cfg is None or not hasattr(cfg, "block_size"):
            raise ValueError(
                "block_size must be provided when the model has no cfg.block_size"
            )
        block_size = cfg.block_size
    block_size = _validate_positive_int("block_size", block_size)

    val_path = Path(data_dir) / "val.bin"
    if not val_path.exists():
        raise FileNotFoundError(f"validation token file not found: {val_path}")

    device = torch.device(device)
    dataset = BinaryDataset(val_path, block_size, device=device)
    generator = torch.Generator().manual_seed(seed)

    confidences: list[float] = []
    correctness: list[bool] = []
    nll_sum = 0.0
    nll_tokens = 0
    n_batches = 0

    model.eval()
    with torch.no_grad():
        for _ in range(max_batches):
            remaining = max_tokens - len(confidences)
            if remaining <= 0:
                break
            x, y = dataset.get_batch(batch_size, generator=generator)
            logits, _ = model(x)
            logits_flat = logits.float().reshape(-1, logits.size(-1))
            targets_flat = y.reshape(-1)
            take = min(remaining, targets_flat.numel())
            logits_flat = logits_flat[:take]
            targets_flat = targets_flat[:take]

            probs = torch.softmax(logits_flat, dim=-1)
            conf, pred = probs.max(dim=-1)
            correct = pred == targets_flat

            loss = F.cross_entropy(
                logits_flat, targets_flat, reduction="mean"
            )
            nll_sum += float(loss.item()) * take
            nll_tokens += take
            confidences.extend(conf.reshape(-1).tolist())
            correctness.extend(correct.reshape(-1).tolist())
            n_batches += 1

    calibration = expected_calibration_error(
        confidences, correctness, n_bins=n_bins
    )
    nll = nll_sum / nll_tokens if nll_tokens > 0 else 0.0
    return {
        "ece": calibration["ece"],
        "mce": calibration["mce"],
        "n_tokens": calibration["n"],
        "n_batches": n_batches,
        "mean_confidence": calibration["mean_confidence"],
        "top1_accuracy": calibration["accuracy"],
        "nll": float(nll),
        "n_bins": n_bins,
        "bins": calibration["bins"],
        "batch_size": batch_size,
        "block_size": block_size,
    }


def _target_sequence_confidences(model, batch, device) -> list[float]:
    max_len = max(
        max(len(example["input_ids"]), len(example["labels"]))
        for example in batch
    )
    if max_len <= 1:
        return [0.0 for _ in batch]
    input_ids = torch.zeros(
        (len(batch), max_len), dtype=torch.long, device=device
    )
    labels = torch.full(
        (len(batch), max_len), -100, dtype=torch.long, device=device
    )
    for i, example in enumerate(batch):
        ids = example["input_ids"]
        lbl = example["labels"]
        if ids:
            input_ids[i, : len(ids)] = torch.tensor(
                ids, dtype=torch.long, device=device
            )
        if lbl:
            labels[i, : len(lbl)] = torch.tensor(
                lbl, dtype=torch.long, device=device
            )
    logits, _ = model(input_ids)
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    safe_labels = shift_labels.clamp(min=0)
    token_log_probs = log_probs.gather(
        -1, safe_labels.unsqueeze(-1)
    ).squeeze(-1)
    mask = shift_labels != -100
    confidences: list[float] = []
    for i in range(len(batch)):
        row = token_log_probs[i][mask[i]]
        if row.numel() == 0:
            confidences.append(0.0)
            continue
        confidence = math.exp(float(row.mean().item()))
        confidences.append(min(1.0, max(0.0, confidence)))
    return confidences


def task_calibration(
    model,
    tokenizer,
    examples,
    device: torch.device | str,
    block_size: int = 128,
    max_new_tokens: int = 8,
    batch_size: int = 32,
    n_bins: int = 10,
) -> dict:
    """Measure greedy exact-match accuracy and calibration on task examples.

    Each example is expected to contain ``prompt``, ``answer``, ``prompt_ids``,
    ``input_ids``, and ``labels`` (as produced by
    :func:`tiny_llm.tasks.build_name_task`). Predictions are produced with
    batched greedy decoding and compared case-insensitively after stripping.
    Confidence is the geometric mean of the model's per-token probabilities
    for the reference target tokens (``labels != -100``), computed from a
    forward pass over ``input_ids`` with the same shifted alignment as
    ``evaluate_task`` (the label at position 0 has no preceding logit and is
    ignored). Examples with no target tokens get confidence ``0.0``.
    """
    if not examples:
        raise ValueError("examples must not be empty")
    block_size = _validate_positive_int("block_size", block_size)
    max_new_tokens = _validate_nonnegative_int("max_new_tokens", max_new_tokens)
    batch_size = _validate_positive_int("batch_size", batch_size)
    n_bins = _validate_positive_int("n_bins", n_bins)
    device = torch.device(device)

    special_to_id = getattr(tokenizer, "special_to_id", None)
    eos_id = (
        special_to_id.get("<|endoftext|>")
        if isinstance(special_to_id, dict)
        else None
    )

    model.eval()
    records: list[dict] = []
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
            predictions = [
                tokenizer.decode(ids).strip() for ids in generated
            ]
            confidences = _target_sequence_confidences(model, batch, device)
            for example, prediction, confidence in zip(
                batch, predictions, confidences
            ):
                correct = prediction.lower() == example["answer"].lower()
                records.append(
                    {
                        "prompt": example["prompt"],
                        "answer": example["answer"],
                        "prediction": prediction,
                        "correct": bool(correct),
                        "confidence": float(confidence),
                    }
                )

    calibration = expected_calibration_error(
        [record["confidence"] for record in records],
        [record["correct"] for record in records],
        n_bins=n_bins,
    )
    return {
        "ece": calibration["ece"],
        "mce": calibration["mce"],
        "n": len(examples),
        "n_bins": n_bins,
        "mean_confidence": calibration["mean_confidence"],
        "accuracy": calibration["accuracy"],
        "bins": calibration["bins"],
        "records": records,
    }
