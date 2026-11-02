"""Build the name-extraction task from TinyStories-style text."""

from __future__ import annotations

import random
import re
from collections import Counter

QUESTION = "What is the name of the character?"

_NAME_RE = re.compile(r"\bnamed ([A-Z][a-z]+)\b")
_EOT = "<|endoftext|>"
_SENTENCE_END = ".!?"
_CLOSING_QUOTES = "\"'”’"


def extract_name(doc: str) -> str | None:
    """Return the first ``named <Name>`` match in ``doc``, or ``None``."""
    match = _NAME_RE.search(doc)
    if match is None:
        return None
    return match.group(1)


def _context_for_match(doc: str, match: re.Match[str]) -> str:
    end = len(doc)
    for i in range(match.end(), len(doc)):
        if doc[i] in _SENTENCE_END:
            end = i + 1
            if end < len(doc) and doc[end] in _CLOSING_QUOTES:
                end += 1
            break
    return doc[:end]


def _build_examples(
    text: str,
    tokenizer,
    block_size: int,
    max_context_tokens: int,
) -> list[dict]:
    examples: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for raw_doc in text.split(_EOT):
        doc = raw_doc.strip()
        if not doc:
            continue
        match = _NAME_RE.search(doc)
        if match is None:
            continue
        name = match.group(1)
        context = _context_for_match(doc, match)
        context_ids = tokenizer.encode(context)
        if len(context_ids) > max_context_tokens:
            context = tokenizer.decode(context_ids[-max_context_tokens:]).strip()
        prompt = f"{context}\nQuestion: {QUESTION}\nAnswer:"
        target = f" {name}{_EOT}"
        prompt_ids = tokenizer.encode(prompt)
        target_ids = tokenizer.encode(target)
        input_ids = prompt_ids + target_ids
        if len(input_ids) > block_size:
            continue
        key = (prompt, name)
        if key in seen:
            continue
        seen.add(key)
        labels = [-100] * len(prompt_ids) + target_ids
        examples.append(
            {
                "prompt": prompt,
                "answer": name,
                "prompt_ids": prompt_ids,
                "target_ids": target_ids,
                "input_ids": input_ids,
                "labels": labels,
            }
        )
    return examples


def _balance_examples(
    examples: list[dict],
    max_per_name: int,
    max_total: int,
    seed: int,
) -> list[dict]:
    rng = random.Random(seed)
    groups: dict[str, list[dict]] = {}
    for example in examples:
        groups.setdefault(example["answer"], []).append(example)
    balanced: list[dict] = []
    for name in sorted(groups):
        group = groups[name]
        rng.shuffle(group)
        balanced.extend(group[:max_per_name])
    rng.shuffle(balanced)
    return balanced[:max_total]


def _mean(values: list[int]) -> float:
    return sum(values) / len(values) if values else 0.0


def build_name_task(
    train_text: str,
    val_text: str,
    tokenizer,
    block_size: int = 128,
    max_train: int = 4000,
    max_eval: int = 1000,
    max_per_name_train: int = 50,
    max_per_name_eval: int = 5,
    max_context_tokens: int = 60,
    seed: int = 1337,
) -> dict:
    """Build balanced name-extraction examples from TinyStories text.

    Each document containing ``named <Name>`` becomes a prompt/answer example
    whose context ends at the sentence containing the first name. Examples are
    deduplicated, filtered by ``block_size``, capped per name, and shuffled
    deterministically with ``seed``.
    """
    train_examples = _build_examples(
        train_text, tokenizer, block_size, max_context_tokens
    )
    eval_examples = _build_examples(
        val_text, tokenizer, block_size, max_context_tokens
    )

    train = _balance_examples(
        train_examples, max_per_name_train, max_train, seed
    )
    eval_set = _balance_examples(
        eval_examples, max_per_name_eval, max_eval, seed
    )

    counts = Counter(example["answer"] for example in train)
    if counts:
        majority_name = min(counts, key=lambda name: (-counts[name], name))
    else:
        majority_name = ""
    if eval_set:
        majority_accuracy = sum(
            1 for example in eval_set if example["answer"] == majority_name
        ) / len(eval_set)
    else:
        majority_accuracy = 0.0

    all_examples = train + eval_set
    stats = {
        "n_train": len(train),
        "n_eval": len(eval_set),
        "avg_prompt_tokens": _mean(
            [len(example["prompt_ids"]) for example in all_examples]
        ),
        "avg_target_tokens": _mean(
            [len(example["target_ids"]) for example in all_examples]
        ),
        "unique_train_names": len({example["answer"] for example in train}),
        "unique_eval_names": len({example["answer"] for example in eval_set}),
        "majority_name": majority_name,
        "majority_baseline_accuracy": majority_accuracy,
    }
    return {
        "question": QUESTION,
        "train": train,
        "eval": eval_set,
        "stats": stats,
    }
