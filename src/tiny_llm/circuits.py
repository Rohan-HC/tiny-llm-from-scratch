"""Circuit-discovery helpers: repeated-sentence copying task and attention analysis."""

from __future__ import annotations

import math
import random
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from .evals import bootstrap_ci

_EOT = "<|endoftext|>"
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def load_sentences(
    text_path,
    tokenizer,
    n_sentences: int = 128,
    min_tokens: int = 8,
    max_tokens: int = 40,
    seed: int = 1337,
) -> list[list[int]]:
    """Load tokenized sentences from a TinyStories-style text file.

    Documents are separated by ``<|endoftext|>`` and each document is split
    into sentences on whitespace following ``.``, ``!``, or ``?``. Sentences
    are stripped, encoded with ``tokenizer.encode``, and kept when their token
    length is in ``[min_tokens, max_tokens]``. Duplicate token sequences are
    dropped (first occurrence wins), the survivors are shuffled with
    ``random.Random(seed)``, and the first ``n_sentences`` are returned.
    """
    if n_sentences < 1:
        raise ValueError(f"n_sentences must be >= 1, got {n_sentences}")
    if min_tokens < 0:
        raise ValueError(f"min_tokens must be >= 0, got {min_tokens}")
    if max_tokens < min_tokens:
        raise ValueError(
            f"max_tokens ({max_tokens}) must be >= min_tokens ({min_tokens})"
        )
    text_path = Path(text_path)
    if not text_path.exists():
        raise FileNotFoundError(f"sentence text file not found: {text_path}")
    text = text_path.read_text(encoding="utf-8")
    sentences: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for raw_doc in text.split(_EOT):
        doc = raw_doc.strip()
        if not doc:
            continue
        for raw_sentence in _SENTENCE_SPLIT_RE.split(doc):
            sentence = raw_sentence.strip()
            if not sentence:
                continue
            ids = [int(token_id) for token_id in tokenizer.encode(sentence)]
            if len(ids) < min_tokens or len(ids) > max_tokens:
                continue
            key = tuple(ids)
            if key in seen:
                continue
            seen.add(key)
            sentences.append(ids)
    rng = random.Random(seed)
    rng.shuffle(sentences)
    if len(sentences) < n_sentences:
        raise ValueError(
            f"found {len(sentences)} unique sentences in range "
            f"[{min_tokens}, {max_tokens}], need {n_sentences}"
        )
    return sentences[:n_sentences]


def build_copy_task(
    text_path,
    tokenizer,
    n_sentences: int = 128,
    min_tokens: int = 8,
    max_tokens: int = 40,
    seed: int = 1337,
) -> dict:
    """Build the repeated-sentence copying task.

    Each row ``i`` of ``clean`` is ``[s_i, s_i]`` and each row of ``corrupt``
    is ``[s2_i, s_i]``, where ``s2_i`` is the next sentence cycled, padded, or
    truncated to the length of ``s_i``. Both tensors are right-padded with
    token id ``0`` to ``2 * max_len`` columns.
    """
    sentences = load_sentences(
        text_path,
        tokenizer,
        n_sentences=n_sentences,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        seed=seed,
    )
    lengths = [len(sentence) for sentence in sentences]
    max_len = max(lengths)
    n = len(sentences)
    clean = torch.zeros((n, 2 * max_len), dtype=torch.long)
    corrupt = torch.zeros((n, 2 * max_len), dtype=torch.long)
    for index, sentence in enumerate(sentences):
        length = lengths[index]
        if length == 0:
            continue
        sentence_tensor = torch.tensor(sentence, dtype=torch.long)
        clean[index, :length] = sentence_tensor
        clean[index, length : 2 * length] = sentence_tensor
        next_sentence = sentences[(index + 1) % n]
        if next_sentence:
            first_copy = (
                next_sentence * (length // len(next_sentence) + 1)
            )[:length]
        else:
            first_copy = [0] * length
        corrupt[index, :length] = torch.tensor(first_copy, dtype=torch.long)
        corrupt[index, length : 2 * length] = sentence_tensor
    return {
        "sentences": sentences,
        "clean": clean,
        "corrupt": corrupt,
        "lengths": lengths,
        "max_len": int(max_len),
        "n_sentences": int(n),
    }


def _copy_accuracies(
    model,
    sequences: torch.Tensor,
    lengths: list[int],
    device: torch.device,
    batch_size: int,
) -> tuple[list[float], list[float]]:
    """Return per-sentence second-copy and first-copy accuracies."""
    second_accuracies: list[float] = []
    first_accuracies: list[float] = []
    with torch.no_grad():
        for start in range(0, len(lengths), batch_size):
            end = min(start + batch_size, len(lengths))
            seq = sequences[start:end].to(device)
            logits, _ = model(seq[:, :-1])
            predictions = logits.argmax(dim=-1)
            for local, row_index in enumerate(range(start, end)):
                length = int(lengths[row_index])
                row_predictions = predictions[local]
                row_tokens = seq[local]
                if length > 0:
                    targets = torch.arange(length, 2 * length, device=device)
                    matches = row_predictions[targets - 1] == row_tokens[targets]
                    second_accuracies.append(float(matches.float().mean().item()))
                else:
                    second_accuracies.append(0.0)
                if length > 1:
                    targets = torch.arange(1, length, device=device)
                    matches = row_predictions[targets - 1] == row_tokens[targets]
                    first_accuracies.append(float(matches.float().mean().item()))
                else:
                    first_accuracies.append(0.0)
    return second_accuracies, first_accuracies


def evaluate_copying(
    model,
    task: dict,
    device,
    batch_size: int = 64,
) -> dict:
    """Evaluate next-token accuracy on the clean and corrupt copying tasks.

    For each sentence of length ``L``, second-copy accuracy averages over
    targets ``t`` in ``[L, 2L)`` and first-copy accuracy over ``t`` in
    ``[1, L)``, comparing ``argmax(logits[:, t - 1])`` with token ``t``.
    ``copying_advantage`` is ``clean_accuracy - corrupt_accuracy`` and the
    confidence intervals are percentile bootstraps over per-sentence values.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    lengths = [int(length) for length in task["lengths"]]
    if not lengths:
        raise ValueError("task must contain at least one sentence")
    device = torch.device(device)
    model.eval()
    clean_second, clean_first = _copy_accuracies(
        model, task["clean"], lengths, device, batch_size
    )
    corrupt_second, _ = _copy_accuracies(
        model, task["corrupt"], lengths, device, batch_size
    )
    clean_accuracy = _mean(clean_second)
    corrupt_accuracy = _mean(corrupt_second)
    first_copy_accuracy = _mean(clean_first)
    advantages = [
        clean - corrupt
        for clean, corrupt in zip(clean_second, corrupt_second)
    ]
    records = [
        {
            "index": index,
            "length": lengths[index],
            "clean_accuracy": clean_second[index],
            "corrupt_accuracy": corrupt_second[index],
            "first_copy_accuracy": clean_first[index],
            "advantage": advantages[index],
        }
        for index in range(len(lengths))
    ]
    return {
        "clean_accuracy": float(clean_accuracy),
        "corrupt_accuracy": float(corrupt_accuracy),
        "first_copy_accuracy": float(first_copy_accuracy),
        "copying_advantage": float(clean_accuracy - corrupt_accuracy),
        "clean_ci": bootstrap_ci(clean_second, seed=1337),
        "corrupt_ci": bootstrap_ci(corrupt_second, seed=1337),
        "advantage_ci": bootstrap_ci(advantages, seed=1337),
        "n_sentences": len(lengths),
        "records": records,
    }


def _forward_with_attention(
    model,
    idx: torch.Tensor,
    layers: set[int] | None = None,
) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    """Recompute attention weights and logits with the model's exact math.

    Returns a mapping from layer index to attention weights of shape
    ``(B, n_head, T, T)`` (only for layers in ``layers``, or all layers when
    ``layers`` is ``None``) and the logits of shape ``(B, T, vocab_size)``.
    """
    batch_size, seq_len = idx.shape
    block_size = model.cfg.block_size
    if seq_len > block_size:
        raise ValueError(
            f"Sequence length {seq_len} exceeds block_size {block_size}"
        )
    if layers is None:
        selected = set(range(len(model.blocks)))
    else:
        selected = set(layers)
    token_emb = model.token_embedding(idx)
    positions = torch.arange(seq_len, device=idx.device)
    x = model.dropout(token_emb + model.position_embedding(positions))
    attention: dict[int, torch.Tensor] = {}
    for layer_index, block in enumerate(model.blocks):
        attn = block.attn
        hidden = block.ln1(x)
        q, k, v = attn.qkv(hidden).split(attn.n_embd, dim=2)
        q = q.view(
            batch_size, seq_len, attn.n_head, attn.head_dim
        ).transpose(1, 2)
        k = k.view(
            batch_size, seq_len, attn.n_head, attn.head_dim
        ).transpose(1, 2)
        v = v.view(
            batch_size, seq_len, attn.n_head, attn.head_dim
        ).transpose(1, 2)
        weights = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(attn.head_dim))
        weights = weights.masked_fill(
            ~attn.causal_mask[:seq_len, :seq_len], float("-inf")
        )
        weights = F.softmax(weights, dim=-1)
        weights = attn.attn_dropout(weights)
        if layer_index in selected:
            attention[layer_index] = weights
        y = weights @ v
        y = y.transpose(1, 2).contiguous().view(
            batch_size, seq_len, attn.n_embd
        )
        x = x + attn.resid_dropout(attn.proj(y))
        x = x + block.mlp(block.ln2(x))
    logits = model.lm_head(model.ln_f(x))
    return attention, logits


def head_scores(
    model,
    task: dict,
    device,
    batch_size: int = 64,
) -> dict:
    """Score every attention head on previous-token, induction, and copy patterns.

    On the clean task, query positions ``i`` in ``[L, min(2L - 1, T))`` (the
    second-copy tokens that have a next-token query) are scored by the
    attention weight from query ``i`` to key ``i - 1`` (``prev_token``), to
    key ``j + 1`` where ``j`` is the first occurrence of token ``i`` in the
    first copy (``induction``), and to key ``i - L`` (``copy``). Scores are
    averaged over all valid ``(row, i)`` positions.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    lengths = [int(length) for length in task["lengths"]]
    if not lengths:
        raise ValueError("task must contain at least one sentence")
    device = torch.device(device)
    model.eval()
    n_layer = len(model.blocks)
    n_head = model.cfg.n_head
    sums = {
        "prev_token": [[0.0] * n_head for _ in range(n_layer)],
        "induction": [[0.0] * n_head for _ in range(n_layer)],
        "copy": [[0.0] * n_head for _ in range(n_layer)],
    }
    n_positions = 0
    with torch.no_grad():
        for start in range(0, len(lengths), batch_size):
            end = min(start + batch_size, len(lengths))
            seq = task["clean"][start:end].to(device)
            idx = seq[:, :-1]
            seq_len = idx.shape[1]
            attention, _ = _forward_with_attention(model, idx)
            row_indices: list[int] = []
            query_indices: list[int] = []
            prev_indices: list[int] = []
            copy_indices: list[int] = []
            induction_rows: list[int] = []
            induction_queries: list[int] = []
            induction_keys: list[int] = []
            for local, row_index in enumerate(range(start, end)):
                length = lengths[row_index]
                stop = min(2 * length - 1, seq_len)
                if stop <= length:
                    continue
                tokens = seq[local].tolist()
                for query in range(length, stop):
                    row_indices.append(local)
                    query_indices.append(query)
                    prev_indices.append(query - 1)
                    copy_indices.append(query - length)
                    first_occurrence = None
                    for candidate in range(length):
                        if tokens[candidate] == tokens[query]:
                            first_occurrence = candidate
                            break
                    if (
                        first_occurrence is not None
                        and first_occurrence + 1 < query
                    ):
                        induction_rows.append(local)
                        induction_queries.append(query)
                        induction_keys.append(first_occurrence + 1)
            if not row_indices:
                continue
            n_positions += len(row_indices)
            row_tensor = torch.tensor(
                row_indices, dtype=torch.long, device=device
            )
            query_tensor = torch.tensor(
                query_indices, dtype=torch.long, device=device
            )
            prev_tensor = torch.tensor(
                prev_indices, dtype=torch.long, device=device
            )
            copy_tensor = torch.tensor(
                copy_indices, dtype=torch.long, device=device
            )
            has_induction = bool(induction_rows)
            if has_induction:
                induction_row_tensor = torch.tensor(
                    induction_rows, dtype=torch.long, device=device
                )
                induction_query_tensor = torch.tensor(
                    induction_queries, dtype=torch.long, device=device
                )
                induction_key_tensor = torch.tensor(
                    induction_keys, dtype=torch.long, device=device
                )
            for layer_index in range(n_layer):
                weights = attention[layer_index].permute(0, 2, 3, 1)
                prev_values = weights[
                    row_tensor, query_tensor, prev_tensor
                ].sum(dim=0)
                copy_values = weights[
                    row_tensor, query_tensor, copy_tensor
                ].sum(dim=0)
                if has_induction:
                    induction_values = weights[
                        induction_row_tensor,
                        induction_query_tensor,
                        induction_key_tensor,
                    ].sum(dim=0)
                else:
                    induction_values = torch.zeros(n_head, device=device)
                for head_index in range(n_head):
                    sums["prev_token"][layer_index][head_index] += float(
                        prev_values[head_index].item()
                    )
                    sums["induction"][layer_index][head_index] += float(
                        induction_values[head_index].item()
                    )
                    sums["copy"][layer_index][head_index] += float(
                        copy_values[head_index].item()
                    )
    scores: dict[str, list[list[float]]] = {}
    for name in ("prev_token", "induction", "copy"):
        if n_positions > 0:
            scores[name] = [
                [
                    sums[name][layer][head] / n_positions
                    for head in range(n_head)
                ]
                for layer in range(n_layer)
            ]
        else:
            scores[name] = [[0.0] * n_head for _ in range(n_layer)]

    def _top(matrix: list[list[float]]) -> list[dict]:
        entries = [
            {
                "layer": layer,
                "head": head,
                "score": float(matrix[layer][head]),
            }
            for layer in range(n_layer)
            for head in range(n_head)
        ]
        entries.sort(
            key=lambda entry: (-entry["score"], entry["layer"], entry["head"])
        )
        return entries

    return {
        "prev_token": scores["prev_token"],
        "induction": scores["induction"],
        "copy": scores["copy"],
        "top_induction": _top(scores["induction"]),
        "top_prev_token": _top(scores["prev_token"]),
        "n_positions": int(n_positions),
    }


def attention_patterns(
    model,
    task: dict,
    device,
    heads: list[tuple[int, int]],
    max_sentences: int = 4,
) -> dict:
    """Capture full attention matrices for selected heads on clean sentences.

    For the first ``max_sentences`` rows of the clean task, returns the
    ``T x T`` attention matrix (``T = 2 * max_len - 1``) for each requested
    ``(layer, head)`` pair, along with the input token ids and sentence
    lengths.
    """
    if max_sentences < 1:
        raise ValueError(f"max_sentences must be >= 1, got {max_sentences}")
    lengths = [int(length) for length in task["lengths"]]
    if not lengths:
        raise ValueError("task must contain at least one sentence")
    device = torch.device(device)
    model.eval()
    n_layer = len(model.blocks)
    n_head = model.cfg.n_head
    parsed_heads: list[tuple[int, int]] = []
    for entry in heads:
        layer, head = int(entry[0]), int(entry[1])
        if not 0 <= layer < n_layer:
            raise ValueError(
                f"layer {layer} is out of range for {n_layer} layers"
            )
        if not 0 <= head < n_head:
            raise ValueError(f"head {head} is out of range for {n_head} heads")
        parsed_heads.append((layer, head))
    n_rows = min(max_sentences, len(lengths))
    seq = task["clean"][:n_rows].to(device)
    idx = seq[:, :-1]
    tokens = idx.tolist()
    if parsed_heads:
        with torch.no_grad():
            attention, _ = _forward_with_attention(
                model, idx, layers={layer for layer, _ in parsed_heads}
            )
    else:
        attention = {}
    head_results = []
    for layer, head in parsed_heads:
        weights = attention[layer]
        patterns = [weights[row, head].tolist() for row in range(n_rows)]
        head_results.append(
            {"layer": layer, "head": head, "patterns": patterns}
        )
    return {
        "heads": head_results,
        "tokens": tokens,
        "lengths": lengths[:n_rows],
        "max_len": int(task["max_len"]),
    }
