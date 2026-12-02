"""Evaluation harness core: bootstrap CIs, perplexity, task accuracy, sampling."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import BinaryDataset
from .finetune import batched_greedy_generate
from .utils import set_seed

_EOT = "<|endoftext|>"
_SENTENCE_END = ".!?"


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _quantile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolated quantile between order statistics."""
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = q * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    low_value = sorted_values[lower]
    high_value = sorted_values[upper]
    return float(low_value + fraction * (high_value - low_value))


def bootstrap_ci(
    values: Sequence[float],
    statistic: Callable[[list[float]], float] | None = None,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 1337,
) -> dict:
    """Percentile bootstrap confidence interval for a statistic of ``values``.

    Resamples ``len(values)`` items with replacement ``n_resamples`` times
    using ``random.Random(seed)`` and evaluates ``statistic`` (the mean by
    default) on each resample. The bounds are the ``(1 - confidence) / 2`` and
    ``1 - (1 - confidence) / 2`` quantiles of the sorted resampled statistics,
    computed by linear interpolation between adjacent order statistics at
    position ``q * (m - 1)`` (the same convention as ``numpy.quantile``'s
    default ``"linear"`` method).
    """
    samples = [float(value) for value in values]
    if not samples:
        raise ValueError("values must not be empty")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if statistic is None:
        statistic = _mean

    estimate = float(statistic(list(samples)))
    rng = random.Random(seed)
    n = len(samples)
    resampled = sorted(
        float(statistic(rng.choices(samples, k=n)))
        for _ in range(n_resamples)
    )
    alpha = (1.0 - confidence) / 2.0
    low = _quantile(resampled, alpha)
    high = _quantile(resampled, 1.0 - alpha)
    return {
        "estimate": estimate,
        "low": low,
        "high": high,
        "confidence": float(confidence),
        "n": n,
        "n_resamples": int(n_resamples),
    }


def evaluate_perplexity(
    model,
    data_dir,
    device,
    block_size: int | None = None,
    batch_size: int = 32,
    max_batches: int = 50,
    seed: int = 1337,
) -> dict:
    """Evaluate token-level perplexity on ``val.bin`` inside ``data_dir``.

    Draws ``max_batches`` batches of ``batch_size`` windows of ``block_size``
    tokens with a seeded ``torch.Generator`` and records the mean
    cross-entropy loss (nats per token) returned by the model for each batch.
    ``loss`` is the mean of the batch losses, ``perplexity`` is ``exp(loss)``,
    ``n_tokens`` is ``n_batches * batch_size * block_size``, and ``ci`` is a
    percentile bootstrap confidence interval over the batch losses.
    """
    val_path = Path(data_dir) / "val.bin"
    if not val_path.exists():
        raise FileNotFoundError(f"validation tokens not found: {val_path}")
    if block_size is None:
        block_size = model.cfg.block_size
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if block_size > model.cfg.block_size:
        raise ValueError(
            f"block_size ({block_size}) exceeds model block_size "
            f"({model.cfg.block_size})"
        )
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if max_batches < 1:
        raise ValueError(f"max_batches must be >= 1, got {max_batches}")

    device = torch.device(device)
    dataset = BinaryDataset(val_path, block_size, device=device)
    generator = torch.Generator().manual_seed(seed)
    model.eval()
    batch_losses: list[float] = []
    with torch.no_grad():
        for _ in range(max_batches):
            x, y = dataset.get_batch(batch_size, generator=generator)
            _, loss = model(x, y)
            batch_losses.append(float(loss.item()))

    loss = sum(batch_losses) / len(batch_losses)
    return {
        "loss": float(loss),
        "perplexity": float(math.exp(loss)),
        "n_tokens": int(len(batch_losses) * batch_size * block_size),
        "n_batches": int(len(batch_losses)),
        "batch_size": int(batch_size),
        "block_size": int(block_size),
        "batch_losses": batch_losses,
        "ci": bootstrap_ci(batch_losses, seed=seed),
    }


def evaluate_name_task(
    model,
    tokenizer,
    examples,
    device,
    block_size: int = 128,
    max_new_tokens: int = 8,
    batch_size: int = 32,
    eos_id: int | None = None,
) -> dict:
    """Evaluate greedy name extraction and target-token loss on examples.

    Predictions come from batched greedy decoding, decoded with
    ``tokenizer.decode(ids).strip()`` and compared to the gold answer
    case-insensitively. Target loss is the cross-entropy over positions whose
    label is not ``-100`` using the same shifted-label convention as
    ``finetune.evaluate_task``; each record also carries its own mean target
    loss and scored-token count (``None`` and ``0`` when an example has no
    scored target tokens). ``hit_token_limit`` is true when the generated
    token list has length ``max_new_tokens`` without containing ``eos_id``;
    the greedy decoder does not append EOS, so reaching the limit means no EOS
    was produced. ``eos_id`` is used as given and is not inferred from the
    tokenizer.
    """
    if not examples:
        raise ValueError("examples must not be empty")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")

    device = torch.device(device)
    model.eval()
    predictions: list[str] = []
    generated_lists: list[list[int]] = []
    per_example_losses: list[float | None] = []
    per_example_tokens: list[int] = []
    total_loss = 0.0
    total_tokens = 0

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
                generated_lists.append(ids)
                predictions.append(tokenizer.decode(ids).strip())

        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            max_len = max(
                max(len(example["input_ids"]), len(example["labels"]))
                for example in batch
            )
            if max_len <= 1:
                for _ in batch:
                    per_example_losses.append(None)
                    per_example_tokens.append(0)
                continue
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
            token_losses = F.cross_entropy(
                logits[:, :-1].reshape(-1, vocab_size),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).reshape(len(batch), max_len - 1)
            valid = labels[:, 1:] != -100
            masked_losses = torch.where(
                valid, token_losses, torch.zeros_like(token_losses)
            )
            loss_sums = masked_losses.sum(dim=1).tolist()
            token_counts = valid.sum(dim=1).tolist()
            for loss_sum, count in zip(loss_sums, token_counts):
                count = int(count)
                per_example_tokens.append(count)
                if count > 0:
                    per_example_losses.append(float(loss_sum) / count)
                else:
                    per_example_losses.append(None)
                total_loss += float(loss_sum)
                total_tokens += count

    target_loss = total_loss / total_tokens if total_tokens > 0 else 0.0
    records: list[dict] = []
    for example, prediction, generated, example_loss, tokens in zip(
        examples,
        predictions,
        generated_lists,
        per_example_losses,
        per_example_tokens,
    ):
        correct = prediction.lower() == example["answer"].lower()
        hit_token_limit = len(generated) == max_new_tokens and (
            eos_id is None or eos_id not in generated
        )
        records.append(
            {
                "prompt": example["prompt"],
                "answer": example["answer"],
                "prediction": prediction,
                "correct": bool(correct),
                "hit_token_limit": bool(hit_token_limit),
                "target_loss": example_loss,
                "target_tokens": int(tokens),
            }
        )

    n_correct = sum(1 for record in records if record["correct"])
    accuracy = n_correct / len(records)
    accuracy_ci = bootstrap_ci(
        [1.0 if record["correct"] else 0.0 for record in records],
        seed=1337,
    )
    return {
        "accuracy": float(accuracy),
        "n_examples": len(records),
        "n_correct": int(n_correct),
        "target_loss": float(target_loss),
        "target_perplexity": float(math.exp(target_loss)),
        "accuracy_ci": accuracy_ci,
        "records": records,
    }


def evaluate_generation(
    model,
    tokenizer,
    prompts,
    device,
    max_new_tokens: int = 48,
    temperature: float = 0.8,
    top_k: int | None = 50,
    top_p: float | None = 0.95,
    seed: int = 1337,
) -> list[dict]:
    """Sample a continuation for each prompt with reproducible per-prompt seeds.

    Each prompt is encoded independently (falling back to ``[0]`` when the
    encoding is empty), the global RNGs are reseeded with ``set_seed(seed)``
    before sampling, and ``model.generate`` is called with the given decoding
    parameters. Reseeding before every prompt makes each continuation depend
    only on ``seed`` and the prompt, so repeated calls are deterministic and a
    prompt's continuation does not depend on its position in the list.
    """
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
    device = torch.device(device)
    model.eval()
    results: list[dict] = []
    for prompt in prompts:
        prompt_ids = [int(tok) for tok in tokenizer.encode(prompt)]
        if not prompt_ids:
            prompt_ids = [0]
        set_seed(seed)
        x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            out = model.generate(
                x,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
        full_ids = [int(tok) for tok in out[0].tolist()]
        continuation_ids = full_ids[len(prompt_ids) :]
        results.append(
            {
                "prompt": prompt,
                "prompt_ids": prompt_ids,
                "continuation_ids": continuation_ids,
                "continuation": tokenizer.decode(continuation_ids),
                "seed": int(seed),
            }
        )
    return results


def _first_sentence(doc: str) -> str:
    for index, char in enumerate(doc):
        if char in _SENTENCE_END:
            return doc[: index + 1].strip()
    return doc.strip()


def load_prompts_from_text(
    path,
    n_prompts: int = 16,
    min_words: int = 6,
    max_words: int = 24,
    seed: int = 1337,
) -> list[str]:
    """Load deterministic writing prompts from a TinyStories-style text file.

    Documents are separated by ``<|endoftext|>``. For each document the first
    sentence (through the first ``.``, ``!``, or ``?``, or the whole document
    when no terminator is present) is stripped and kept when its whitespace
    word count is in ``[min_words, max_words]``. Duplicate sentences are
    dropped (first occurrence wins), the survivors are shuffled with
    ``random.Random(seed)``, and the first ``n_prompts`` are returned (fewer
    when the file yields fewer unique sentences).
    """
    if n_prompts < 1:
        raise ValueError(f"n_prompts must be >= 1, got {n_prompts}")
    if min_words < 0:
        raise ValueError(f"min_words must be >= 0, got {min_words}")
    if max_words < min_words:
        raise ValueError(
            f"max_words ({max_words}) must be >= min_words ({min_words})"
        )
    text_path = Path(path)
    if not text_path.exists():
        raise FileNotFoundError(f"prompt text file not found: {text_path}")
    text = text_path.read_text(encoding="utf-8")
    sentences: list[str] = []
    seen: set[str] = set()
    for raw_doc in text.split(_EOT):
        doc = raw_doc.strip()
        if not doc:
            continue
        sentence = _first_sentence(doc)
        if not sentence:
            continue
        word_count = len(sentence.split())
        if word_count < min_words or word_count > max_words:
            continue
        if sentence in seen:
            continue
        seen.add(sentence)
        sentences.append(sentence)
    rng = random.Random(seed)
    rng.shuffle(sentences)
    return sentences[:n_prompts]
