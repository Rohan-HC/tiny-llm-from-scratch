import copy

import pytest
import torch

from tiny_llm.config import ModelConfig
from tiny_llm.kv_cache import KVCache
from tiny_llm.model import GPT
from tiny_llm.speculative import speculative_generate


def _make_model(cfg: ModelConfig, seed: int, scale: float = 4.0) -> GPT:
    # Scale the random weights so greedy tokens depend on context; an
    # untrained tiny model otherwise emits a constant token and cache
    # misalignment would go undetected.
    torch.manual_seed(seed)
    model = GPT(cfg).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.mul_(scale)
    return model


def _prompt(length: int, seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    return torch.randint(0, 64, (1, length), dtype=torch.long)


def _check_stats(
    result: dict,
    prompt_ids: list[int],
    max_new_tokens: int,
    vocab_size: int,
) -> None:
    tokens = result["tokens"]
    assert result["output_ids"] == prompt_ids + tokens
    assert len(tokens) <= max_new_tokens
    assert all(0 <= tok < vocab_size for tok in tokens)
    assert result["proposed"] >= result["accepted"] >= 0
    assert 0.0 <= result["acceptance_rate"] <= 1.0
    if result["proposed"] > 0:
        assert result["acceptance_rate"] == pytest.approx(
            result["accepted"] / result["proposed"]
        )
    else:
        assert result["acceptance_rate"] == 0.0
    if result["rounds"] > 0:
        assert result["tokens_per_round"] == pytest.approx(
            len(tokens) / result["rounds"]
        )
    else:
        assert result["tokens_per_round"] == 0.0


@pytest.fixture
def target_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=64,
        block_size=32,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )


@pytest.fixture
def draft_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=64,
        block_size=32,
        n_layer=1,
        n_head=2,
        n_embd=16,
        dropout=0.0,
    )


@pytest.fixture
def target(target_cfg: ModelConfig) -> GPT:
    return _make_model(target_cfg, seed=0)


@pytest.fixture
def draft(draft_cfg: ModelConfig) -> GPT:
    return _make_model(draft_cfg, seed=1)


@pytest.mark.parametrize(
    ("prompt_len", "max_new_tokens"),
    [(3, 12), (3, 20), (5, 16), (8, 12), (8, 20)],
)
@pytest.mark.parametrize("draft_tokens", [1, 3, 5])
def test_greedy_matches_uncached_generation(
    target: GPT,
    draft: GPT,
    prompt_len: int,
    max_new_tokens: int,
    draft_tokens: int,
) -> None:
    idx = _prompt(prompt_len, seed=100 + prompt_len)
    expected = target.generate(idx, max_new_tokens, temperature=0)[
        0, prompt_len:
    ].tolist()
    result = speculative_generate(
        target,
        draft,
        idx,
        max_new_tokens,
        draft_tokens=draft_tokens,
        temperature=0.0,
    )
    assert result["tokens"] == expected
    assert len(result["tokens"]) == max_new_tokens
    assert result["rounds"] >= 1
    _check_stats(
        result, idx[0].tolist(), max_new_tokens, target.cfg.vocab_size
    )


def test_sampling_is_deterministic_with_seed(target: GPT, draft: GPT) -> None:
    idx = _prompt(5, seed=105)
    first = speculative_generate(
        target, draft, idx, 16, draft_tokens=5, temperature=0.8, seed=0
    )
    second = speculative_generate(
        target, draft, idx, 16, draft_tokens=5, temperature=0.8, seed=0
    )
    assert first["tokens"] == second["tokens"]
    assert len(first["tokens"]) == 16
    assert first["rounds"] >= 1
    _check_stats(first, idx[0].tolist(), 16, target.cfg.vocab_size)

    other = speculative_generate(
        target, draft, idx, 16, draft_tokens=5, temperature=0.8, seed=1
    )
    assert other["tokens"] != first["tokens"]
    _check_stats(other, idx[0].tolist(), 16, target.cfg.vocab_size)


def test_eos_stops_generation(target: GPT, draft: GPT) -> None:
    idx = _prompt(5, seed=105)
    generated = target.generate(idx, 16, temperature=0)[0, 5:].tolist()
    eos_id = generated[2]
    result = speculative_generate(
        target,
        draft,
        idx,
        16,
        draft_tokens=5,
        temperature=0.0,
        eos_id=eos_id,
    )
    assert result["tokens"] == generated[:3]
    assert len(result["tokens"]) <= 3
    assert result["tokens"][-1] == eos_id
    assert result["output_ids"][-1] == eos_id
    _check_stats(result, idx[0].tolist(), 16, target.cfg.vocab_size)

    first_eos = speculative_generate(
        target,
        draft,
        idx,
        16,
        draft_tokens=5,
        temperature=0.0,
        eos_id=generated[0],
    )
    assert first_eos["tokens"] == [generated[0]]
    assert first_eos["rounds"] == 0
    assert first_eos["proposed"] == 0
    assert first_eos["accepted"] == 0
    assert first_eos["acceptance_rate"] == 0.0
    assert first_eos["tokens_per_round"] == 0.0
    _check_stats(first_eos, idx[0].tolist(), 16, target.cfg.vocab_size)

    sampled = speculative_generate(
        target, draft, idx, 16, draft_tokens=5, temperature=0.8, seed=0
    )
    sampled_eos = sampled["tokens"][3]
    stopped = speculative_generate(
        target,
        draft,
        idx,
        16,
        draft_tokens=5,
        temperature=0.8,
        seed=0,
        eos_id=sampled_eos,
    )
    assert stopped["tokens"] == sampled["tokens"][:4]
    assert stopped["tokens"][-1] == sampled_eos
    assert sampled_eos not in stopped["tokens"][:-1]
    _check_stats(stopped, idx[0].tolist(), 16, target.cfg.vocab_size)


def test_zero_max_new_tokens(target: GPT, draft: GPT) -> None:
    idx = _prompt(5, seed=105)
    result = speculative_generate(target, draft, idx, 0)
    assert result == {
        "tokens": [],
        "output_ids": idx[0].tolist(),
        "proposed": 0,
        "accepted": 0,
        "acceptance_rate": 0.0,
        "rounds": 0,
        "tokens_per_round": 0.0,
    }


def test_max_new_tokens_one(target: GPT, draft: GPT) -> None:
    idx = _prompt(5, seed=105)
    expected = target.generate(idx, 1, temperature=0)[0, 5:].tolist()
    result = speculative_generate(
        target, draft, idx, 1, draft_tokens=5, temperature=0.0
    )
    assert result["tokens"] == expected
    assert result["rounds"] == 0
    assert result["proposed"] == 0
    assert result["accepted"] == 0
    assert result["acceptance_rate"] == 0.0
    assert result["tokens_per_round"] == 0.0
    _check_stats(result, idx[0].tolist(), 1, target.cfg.vocab_size)


def test_draft_tokens_larger_than_max_new_tokens(
    target: GPT, draft: GPT
) -> None:
    idx = _prompt(5, seed=105)
    expected = target.generate(idx, 4, temperature=0)[0, 5:].tolist()
    result = speculative_generate(
        target, draft, idx, 4, draft_tokens=10, temperature=0.0
    )
    assert result["tokens"] == expected
    assert len(result["tokens"]) == 4
    assert result["proposed"] <= 6
    _check_stats(result, idx[0].tolist(), 4, target.cfg.vocab_size)


def test_block_size_validation(target: GPT, draft: GPT) -> None:
    idx = _prompt(20, seed=7)
    with pytest.raises(ValueError):
        speculative_generate(
            target, draft, idx, 13, draft_tokens=5, temperature=0.0
        )

    result = speculative_generate(
        target, draft, idx, 12, draft_tokens=5, temperature=0.0
    )
    expected = target.generate(idx, 12, temperature=0)[0, 20:].tolist()
    assert result["tokens"] == expected
    assert len(result["tokens"]) == 12

    small_draft = _make_model(
        ModelConfig(
            vocab_size=64,
            block_size=16,
            n_layer=1,
            n_head=2,
            n_embd=16,
            dropout=0.0,
        ),
        seed=1,
    )
    idx10 = _prompt(10, seed=8)
    with pytest.raises(ValueError):
        speculative_generate(
            target, small_draft, idx10, 7, draft_tokens=5, temperature=0.0
        )

    small_target = _make_model(
        ModelConfig(
            vocab_size=64,
            block_size=16,
            n_layer=2,
            n_head=2,
            n_embd=32,
            dropout=0.0,
        ),
        seed=0,
    )
    with pytest.raises(ValueError):
        speculative_generate(
            small_target, draft, idx10, 7, draft_tokens=5, temperature=0.0
        )


def test_perfect_draft_accepts_everything(target: GPT) -> None:
    draft = copy.deepcopy(target)
    idx = _prompt(5, seed=105)
    expected = target.generate(idx, 16, temperature=0)[0, 5:].tolist()
    result = speculative_generate(
        target, draft, idx, 16, draft_tokens=5, temperature=0.0
    )
    assert result["tokens"] == expected
    assert result["accepted"] == result["proposed"]
    assert result["acceptance_rate"] == 1.0
    assert result["rounds"] >= 1
    _check_stats(result, idx[0].tolist(), 16, target.cfg.vocab_size)


def test_partial_acceptance_with_perturbed_draft(target: GPT) -> None:
    draft = copy.deepcopy(target)
    torch.manual_seed(99)
    with torch.no_grad():
        draft.blocks[1].attn.qkv.weight.add_(
            torch.randn_like(draft.blocks[1].attn.qkv.weight) * 0.1
        )
    idx = _prompt(5, seed=105)
    expected = target.generate(idx, 16, temperature=0)[0, 5:].tolist()
    result = speculative_generate(
        target, draft, idx, 16, draft_tokens=5, temperature=0.0
    )
    assert result["tokens"] == expected
    assert 0 < result["accepted"] < result["proposed"]
    assert 0.0 < result["acceptance_rate"] < 1.0
    _check_stats(result, idx[0].tolist(), 16, target.cfg.vocab_size)


def test_cache_invariant_lengths(
    target: GPT, draft: GPT, monkeypatch: pytest.MonkeyPatch
) -> None:
    idx = _prompt(5, seed=105)
    records: list[tuple[int, int, int]] = []
    original_truncate = KVCache.truncate

    def recording_truncate(self, lengths):
        original_truncate(self, lengths)
        records.append(
            (self.n_layer, self.head_dim, int(self.length[0].item()))
        )

    monkeypatch.setattr(KVCache, "truncate", recording_truncate)
    result = speculative_generate(
        target, draft, idx, 16, draft_tokens=5, temperature=0.0
    )

    expected_len = idx.shape[1] + len(result["tokens"]) - 1
    target_key = (
        target.cfg.n_layer,
        target.cfg.n_embd // target.cfg.n_head,
    )
    draft_key = (draft.cfg.n_layer, draft.cfg.n_embd // draft.cfg.n_head)
    target_lengths = [
        length
        for n_layer, head_dim, length in records
        if (n_layer, head_dim) == target_key
    ]
    draft_lengths = [
        length
        for n_layer, head_dim, length in records
        if (n_layer, head_dim) == draft_key
    ]
    assert target_lengths and draft_lengths
    assert target_lengths[-1] == expected_len
    assert draft_lengths[-1] == expected_len
    assert all(
        idx.shape[1] <= length <= idx.shape[1] + 16
        for length in target_lengths + draft_lengths
    )


def test_cached_forwards_start_at_cache_length(
    target: GPT, draft: GPT
) -> None:
    idx = _prompt(5, seed=105)
    calls: list[tuple[str, int, int]] = []

    def make_hook(name: str):
        def hook(module, args, kwargs):
            cache = kwargs.get("cache")
            positions = kwargs.get("positions")
            if cache is None:
                return
            assert positions is not None
            assert positions.shape[0] == 1
            assert int(positions[0, 0].item()) == int(cache.length[0].item())
            if positions.shape[1] > 1:
                diffs = positions[0, 1:] - positions[0, :-1]
                assert bool((diffs == 1).all())
            calls.append(
                (name, int(positions[0, 0].item()), positions.shape[1])
            )

        return hook

    handle_target = target.register_forward_pre_hook(
        make_hook("target"), with_kwargs=True
    )
    handle_draft = draft.register_forward_pre_hook(
        make_hook("draft"), with_kwargs=True
    )
    try:
        result = speculative_generate(
            target, draft, idx, 16, draft_tokens=5, temperature=0.0
        )
    finally:
        handle_target.remove()
        handle_draft.remove()

    expected = target.generate(idx, 16, temperature=0)[0, 5:].tolist()
    assert result["tokens"] == expected
    assert calls[0] == ("target", 0, 5)
    assert calls[1] == ("draft", 0, 5)
    assert any(name == "target" and length > 1 for name, _, length in calls)


def test_invalid_inputs(target: GPT, draft: GPT) -> None:
    idx = _prompt(5, seed=105)
    with pytest.raises(ValueError):
        speculative_generate(target, draft, idx, -1)
    with pytest.raises(ValueError):
        speculative_generate(target, draft, idx, 4, draft_tokens=0)
    with pytest.raises(ValueError):
        speculative_generate(target, draft, idx[0], 4)
    with pytest.raises(ValueError):
        speculative_generate(target, draft, torch.cat([idx, idx], dim=0), 4)
