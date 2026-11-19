"""Speculative decoding with a small draft model and a target model."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .kv_cache import KVCache, decode_step, prefill


def _sample_token(
    logits: torch.Tensor,
    temperature: float,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Pick one token per row: argmax when greedy, otherwise multinomial."""
    if temperature <= 0:
        return torch.argmax(logits, dim=-1)
    probs = F.softmax(logits.float() / temperature, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


@torch.no_grad()
def speculative_generate(
    target,
    draft,
    idx: torch.Tensor,
    max_new_tokens: int,
    draft_tokens: int = 5,
    temperature: float = 0.0,
    eos_id: int | None = None,
    seed: int | None = None,
) -> dict:
    """Generate tokens from ``target`` with ``draft`` proposing candidates.

    Both models keep a KV cache containing the prompt plus every generated
    token except the most recently produced token ``next_token``.  Each round
    the draft proposes up to ``draft_tokens`` tokens starting from
    ``next_token``; the target verifies them in one forward pass over
    ``[next_token, d_0, ..., d_{K-1}]`` and the accepted tokens plus the
    target's correction (or bonus token) are appended to the output.

    Greedy decoding (``temperature <= 0``) produces exactly the same tokens as
    :meth:`tiny_llm.model.GPT.generate` with ``temperature=0``.  For
    ``temperature > 0``, standard speculative sampling is used and ``seed``
    makes the run reproducible.
    """
    if idx.ndim != 2 or idx.shape[0] != 1:
        raise ValueError(f"idx must have shape (1, T), got {tuple(idx.shape)}")
    T = idx.shape[1]
    if T == 0:
        raise ValueError("idx must contain at least one prompt token")
    if max_new_tokens < 0:
        raise ValueError(
            f"max_new_tokens must be non-negative, got {max_new_tokens}"
        )
    if draft_tokens < 1:
        raise ValueError(f"draft_tokens must be positive, got {draft_tokens}")
    if (
        T + max_new_tokens > target.cfg.block_size
        or T + max_new_tokens > draft.cfg.block_size
    ):
        raise ValueError(
            f"T + max_new_tokens ({T + max_new_tokens}) exceeds block_size "
            f"(target {target.cfg.block_size}, draft {draft.cfg.block_size})"
        )
    if target.cfg.vocab_size != draft.cfg.vocab_size:
        raise ValueError(
            f"target vocab_size ({target.cfg.vocab_size}) does not match "
            f"draft vocab_size ({draft.cfg.vocab_size})"
        )

    prompt_ids = [int(tok) for tok in idx[0].tolist()]
    if max_new_tokens == 0:
        return {
            "tokens": [],
            "output_ids": list(prompt_ids),
            "proposed": 0,
            "accepted": 0,
            "acceptance_rate": 0.0,
            "rounds": 0,
            "tokens_per_round": 0.0,
        }

    device = idx.device
    greedy = temperature <= 0
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)

    target_cache = KVCache.for_model(
        target,
        max_len=target.cfg.block_size,
        batch_size=1,
        device=device,
        dtype=next(target.parameters()).dtype,
    )
    draft_cache = KVCache.for_model(
        draft,
        max_len=draft.cfg.block_size,
        batch_size=1,
        device=device,
        dtype=next(draft.parameters()).dtype,
    )
    target_logits = prefill(target, idx, target_cache)
    prefill(draft, idx, draft_cache)
    target_len = T
    draft_len = T
    arange = torch.arange(draft_tokens + 1, device=device)

    next_token = _sample_token(target_logits, temperature, generator)
    output = [int(next_token.item())]
    stopped = eos_id is not None and output[0] == eos_id

    proposed = 0
    accepted = 0
    rounds = 0

    while len(output) < max_new_tokens and not stopped:
        rounds += 1
        old_len = len(output)
        remaining = max_new_tokens - old_len
        K = min(draft_tokens, remaining)

        draft_logits_list: list[torch.Tensor] = []
        draft_tokens_list: list[torch.Tensor] = []
        tok = next_token
        for _ in range(K):
            d_logits = decode_step(draft, tok, draft_cache)
            draft_logits_list.append(d_logits)
            d = _sample_token(d_logits, temperature, generator)
            draft_tokens_list.append(d)
            tok = d
        proposed += K
        draft_len += K

        verify_ids = torch.stack([next_token, *draft_tokens_list]).view(1, K + 1)
        start_len = target_len
        positions = start_len + arange[: K + 1].unsqueeze(0)
        logits, _ = target(verify_ids, cache=target_cache, positions=positions)
        target_len = start_len + K + 1

        accepted_count = 0
        if greedy:
            target_tokens = torch.argmax(logits, dim=-1)
            draft_stack = torch.stack(draft_tokens_list).view(-1)
            matches = target_tokens[0, :K] == draft_stack
            accepted_count = int(matches.to(torch.int).cumprod(0).sum().item())
            correction = target_tokens[0, accepted_count]
            new_tokens_t = torch.cat(
                [draft_stack[:accepted_count], correction.view(1)]
            )
            new_tokens = new_tokens_t.tolist()
        else:
            correction = None
            for i in range(K):
                p = F.softmax(logits[:, i, :].float() / temperature, dim=-1)
                q = F.softmax(
                    draft_logits_list[i].float() / temperature, dim=-1
                )
                x = int(draft_tokens_list[i].item())
                p_x = float(p[0, x].item())
                q_x = float(q[0, x].item())
                if q_x <= 0.0:
                    accept = p_x > 0.0
                else:
                    ratio = min(1.0, p_x / q_x)
                    u = float(
                        torch.rand(1, generator=generator, device=device).item()
                    )
                    accept = u < ratio
                if accept:
                    accepted_count += 1
                    continue
                corrected_probs = torch.clamp(p - q, min=0.0)
                total = float(corrected_probs.sum().item())
                if total <= 0.0:
                    corrected_probs = p
                else:
                    corrected_probs = corrected_probs / total
                correction = torch.multinomial(
                    corrected_probs, num_samples=1, generator=generator
                ).squeeze(-1)
                break
            if correction is None:
                p_last = F.softmax(
                    logits[:, K, :].float() / temperature, dim=-1
                )
                correction = torch.multinomial(
                    p_last, num_samples=1, generator=generator
                ).squeeze(-1)
            new_tokens = [
                int(d.item()) for d in draft_tokens_list[:accepted_count]
            ]
            new_tokens.append(int(correction.item()))

        accepted += accepted_count
        new_tokens = new_tokens[:remaining]

        appended: list[int] = []
        for tok_id in new_tokens:
            output.append(tok_id)
            appended.append(tok_id)
            if eos_id is not None and tok_id == eos_id:
                stopped = True
                break

        if appended:
            next_token = torch.tensor(
                [appended[-1]], dtype=torch.long, device=device
            )

        new_cache_len = T + len(output) - 1
        target_cache.truncate([new_cache_len])
        target_len = new_cache_len
        if new_cache_len > draft_len:
            decode_step(draft, draft_tokens_list[K - 1], draft_cache)
            draft_len += 1
        draft_cache.truncate([new_cache_len])
        draft_len = new_cache_len

    tokens = output
    return {
        "tokens": tokens,
        "output_ids": list(prompt_ids) + tokens,
        "proposed": proposed,
        "accepted": accepted,
        "acceptance_rate": accepted / proposed if proposed > 0 else 0.0,
        "rounds": rounds,
        "tokens_per_round": len(tokens) / rounds if rounds > 0 else 0.0,
    }
