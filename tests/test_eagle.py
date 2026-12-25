import numpy as np
import pytest
import torch

from tiny_llm.config import ModelConfig
from tiny_llm.eagle import (
    EagleDraftHead,
    _greedy_accept,
    benchmark_eagle,
    collect_hidden_states,
    draft_head_loss,
    eagle_generate,
    load_draft_checkpoint,
    sample_sequences,
    save_draft_checkpoint,
)
from tiny_llm.kv_cache import KVCache, generate_cached
from tiny_llm.model import GPT


def _make_model(cfg: ModelConfig, seed: int, scale: float = 4.0) -> GPT:
    torch.manual_seed(seed)
    model = GPT(cfg).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.mul_(scale)
    return model


def _make_draft_head(
    n_embd: int,
    n_head: int = 2,
    n_layer: int = 1,
    block_size: int = 32,
    seed: int = 1,
    scale: float = 1.0,
) -> EagleDraftHead:
    torch.manual_seed(seed)
    head = EagleDraftHead(
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        block_size=block_size,
    ).eval()
    with torch.no_grad():
        for param in head.parameters():
            param.mul_(scale)
    return head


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
        assert result["acceptance_length"] == pytest.approx(
            len(tokens) / result["rounds"]
        )
        assert result["mean_accepted_draft_tokens"] == pytest.approx(
            result["accepted"] / result["rounds"]
        )
    else:
        assert result["tokens_per_round"] == 0.0
        assert result["acceptance_length"] == 0.0
        assert result["mean_accepted_draft_tokens"] == 0.0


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
def target(target_cfg: ModelConfig) -> GPT:
    return _make_model(target_cfg, seed=0)


@pytest.fixture
def draft_head() -> EagleDraftHead:
    return _make_draft_head(n_embd=32, n_head=2, n_layer=1, block_size=32, seed=1)


def test_draft_head_shapes_and_forward() -> None:
    head = EagleDraftHead(n_embd=32, n_head=2, n_layer=1, block_size=32)
    hidden = torch.randn(2, 5, 32)
    embeds = torch.randn(2, 5, 32)
    out = head(hidden, embeds)
    assert out.shape == (2, 5, 32)
    assert torch.isfinite(out).all()

    explicit = head(hidden, embeds, positions=torch.arange(5).expand(2, 5))
    assert torch.allclose(out, explicit, atol=1e-6)

    assert head.num_params() > 0
    cfg = head.config_dict()
    clone = EagleDraftHead.from_config(cfg)
    assert clone.config_dict() == cfg

    with pytest.raises(ValueError):
        head(hidden, torch.randn(2, 5, 16))
    with pytest.raises(ValueError):
        head(torch.randn(2, 5, 16), torch.randn(2, 5, 16))
    with pytest.raises(ValueError):
        head(torch.randn(2, 0, 32), torch.randn(2, 0, 32))
    with pytest.raises(ValueError):
        head(hidden, embeds, positions=torch.zeros(2, 4, dtype=torch.long))
    with pytest.raises(ValueError):
        head(hidden, embeds, positions=torch.full((2, 5), -1, dtype=torch.long))
    with pytest.raises(ValueError):
        head(
            hidden,
            embeds,
            positions=torch.full((2, 5), 32, dtype=torch.long),
        )


def test_draft_head_cached_matches_full() -> None:
    head = _make_draft_head(n_embd=32, n_head=2, n_layer=1, block_size=32, seed=3)
    hidden = torch.randn(1, 6, 32)
    embeds = torch.randn(1, 6, 32)
    full = head(hidden, embeds)

    cache = KVCache(
        n_layer=1,
        n_head=2,
        head_dim=16,
        max_len=32,
        batch_size=1,
    )
    steps = []
    for t in range(6):
        out = head(hidden[:, t : t + 1], embeds[:, t : t + 1], cache=cache)
        steps.append(out)
        assert int(cache.length[0].item()) == t + 1
    cached = torch.cat(steps, dim=1)
    assert torch.allclose(full, cached, atol=1e-5)


def test_greedy_accept_logic() -> None:
    target_tokens = torch.tensor([1, 2, 3, 4, 5])
    accepted, correction = _greedy_accept(target_tokens, torch.tensor([1, 2, 9, 4]))
    assert accepted == 2
    assert int(correction.item()) == 3

    accepted, correction = _greedy_accept(target_tokens, torch.tensor([1, 2, 3, 4]))
    assert accepted == 4
    assert int(correction.item()) == 5

    accepted, correction = _greedy_accept(target_tokens, torch.tensor([9, 8, 7, 6]))
    assert accepted == 0
    assert int(correction.item()) == 1

    accepted, correction = _greedy_accept(torch.tensor([7]), torch.tensor([]))
    assert accepted == 0
    assert int(correction.item()) == 7

    with pytest.raises(ValueError):
        _greedy_accept(torch.tensor([1, 2]), torch.tensor([1, 2]))
    with pytest.raises(ValueError):
        _greedy_accept(torch.tensor([[1, 2]]), torch.tensor([1]))


@pytest.mark.parametrize(
    ("prompt_len", "max_new_tokens"),
    [(3, 12), (3, 20), (5, 16), (8, 12), (8, 20)],
)
@pytest.mark.parametrize("draft_tokens", [1, 3, 5])
def test_eagle_greedy_matches_uncached_generation(
    target: GPT,
    draft_head: EagleDraftHead,
    prompt_len: int,
    max_new_tokens: int,
    draft_tokens: int,
) -> None:
    idx = _prompt(prompt_len, seed=100 + prompt_len)
    expected = target.generate(idx, max_new_tokens, temperature=0)[
        0, prompt_len:
    ].tolist()
    result = eagle_generate(
        target,
        draft_head,
        idx,
        max_new_tokens,
        draft_tokens=draft_tokens,
        temperature=0.0,
    )
    assert result["tokens"] == expected
    assert len(result["tokens"]) == max_new_tokens
    assert result["rounds"] >= 1
    _check_stats(result, idx[0].tolist(), max_new_tokens, target.cfg.vocab_size)


def test_eagle_greedy_matches_cached_generation(
    target: GPT, draft_head: EagleDraftHead
) -> None:
    idx = _prompt(5, seed=105)
    expected = generate_cached(target, idx, 16, temperature=0.0)[0, 5:].tolist()
    result = eagle_generate(
        target, draft_head, idx, 16, draft_tokens=4, temperature=0.0
    )
    assert result["tokens"] == expected
    _check_stats(result, idx[0].tolist(), 16, target.cfg.vocab_size)


def test_eagle_sampling_is_deterministic_with_seed(
    target: GPT, draft_head: EagleDraftHead
) -> None:
    idx = _prompt(5, seed=105)
    first = eagle_generate(
        target, draft_head, idx, 16, draft_tokens=5, temperature=0.8, seed=0
    )
    second = eagle_generate(
        target, draft_head, idx, 16, draft_tokens=5, temperature=0.8, seed=0
    )
    assert first["tokens"] == second["tokens"]
    assert len(first["tokens"]) == 16
    assert first["rounds"] >= 1
    _check_stats(first, idx[0].tolist(), 16, target.cfg.vocab_size)

    other = eagle_generate(
        target, draft_head, idx, 16, draft_tokens=5, temperature=0.8, seed=1
    )
    assert other["tokens"] != first["tokens"]
    _check_stats(other, idx[0].tolist(), 16, target.cfg.vocab_size)


def test_eagle_eos_stops_generation(
    target: GPT, draft_head: EagleDraftHead
) -> None:
    idx = _prompt(5, seed=105)
    generated = target.generate(idx, 16, temperature=0)[0, 5:].tolist()
    eos_id = generated[2]
    result = eagle_generate(
        target,
        draft_head,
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

    first_eos = eagle_generate(
        target,
        draft_head,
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


def test_eagle_zero_max_new_tokens(
    target: GPT, draft_head: EagleDraftHead
) -> None:
    idx = _prompt(5, seed=105)
    result = eagle_generate(target, draft_head, idx, 0)
    assert result == {
        "tokens": [],
        "output_ids": idx[0].tolist(),
        "proposed": 0,
        "accepted": 0,
        "acceptance_rate": 0.0,
        "rounds": 0,
        "tokens_per_round": 0.0,
        "acceptance_length": 0.0,
        "mean_accepted_draft_tokens": 0.0,
    }


def test_eagle_max_new_tokens_one(
    target: GPT, draft_head: EagleDraftHead
) -> None:
    idx = _prompt(5, seed=105)
    expected = target.generate(idx, 1, temperature=0)[0, 5:].tolist()
    result = eagle_generate(
        target, draft_head, idx, 1, draft_tokens=5, temperature=0.0
    )
    assert result["tokens"] == expected
    assert result["rounds"] == 0
    assert result["proposed"] == 0
    assert result["accepted"] == 0
    assert result["acceptance_rate"] == 0.0
    assert result["tokens_per_round"] == 0.0
    _check_stats(result, idx[0].tolist(), 1, target.cfg.vocab_size)


def test_eagle_draft_tokens_larger_than_max_new_tokens(
    target: GPT, draft_head: EagleDraftHead
) -> None:
    idx = _prompt(5, seed=105)
    expected = target.generate(idx, 4, temperature=0)[0, 5:].tolist()
    result = eagle_generate(
        target, draft_head, idx, 4, draft_tokens=10, temperature=0.0
    )
    assert result["tokens"] == expected
    assert len(result["tokens"]) == 4
    assert result["proposed"] <= 6
    _check_stats(result, idx[0].tolist(), 4, target.cfg.vocab_size)


def test_eagle_block_size_validation(
    target: GPT, draft_head: EagleDraftHead
) -> None:
    idx = _prompt(20, seed=7)
    with pytest.raises(ValueError):
        eagle_generate(
            target, draft_head, idx, 13, draft_tokens=5, temperature=0.0
        )

    result = eagle_generate(
        target, draft_head, idx, 12, draft_tokens=5, temperature=0.0
    )
    expected = target.generate(idx, 12, temperature=0)[0, 20:].tolist()
    assert result["tokens"] == expected
    assert len(result["tokens"]) == 12

    small_draft_head = _make_draft_head(
        n_embd=32, n_head=2, n_layer=1, block_size=16, seed=1
    )
    idx10 = _prompt(10, seed=8)
    with pytest.raises(ValueError):
        eagle_generate(
            target, small_draft_head, idx10, 7, draft_tokens=5, temperature=0.0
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
        eagle_generate(
            small_target, draft_head, idx10, 7, draft_tokens=5, temperature=0.0
        )


def test_eagle_invalid_inputs(
    target: GPT, draft_head: EagleDraftHead
) -> None:
    idx = _prompt(5, seed=105)
    with pytest.raises(ValueError):
        eagle_generate(target, draft_head, idx, -1)
    with pytest.raises(ValueError):
        eagle_generate(target, draft_head, idx, 4, draft_tokens=0)
    with pytest.raises(ValueError):
        eagle_generate(target, draft_head, idx[0], 4)
    with pytest.raises(ValueError):
        eagle_generate(target, draft_head, torch.cat([idx, idx], dim=0), 4)
    with pytest.raises(ValueError):
        eagle_generate(target, draft_head, idx, 4, eos_id=64)
    wrong_head = _make_draft_head(
        n_embd=16, n_head=2, n_layer=1, block_size=32, seed=1
    )
    with pytest.raises(ValueError):
        eagle_generate(target, wrong_head, idx, 4)


def test_eagle_cache_invariant_lengths(
    target: GPT, draft_head: EagleDraftHead, monkeypatch: pytest.MonkeyPatch
) -> None:
    idx = _prompt(5, seed=105)
    expected = target.generate(idx, 16, temperature=0)[0, 5:].tolist()
    forbidden = set(expected)
    bad_token = next(
        tok for tok in range(target.cfg.vocab_size) if tok not in forbidden
    )
    torch.manual_seed(0)
    bad_hidden = None
    for _ in range(10000):
        candidate = torch.randn(target.cfg.n_embd)
        if int(target.lm_head(candidate).argmax().item()) == bad_token:
            bad_hidden = candidate
            break
    assert bad_hidden is not None

    class _ConstantNorm(torch.nn.Module):
        def __init__(self, value: torch.Tensor) -> None:
            super().__init__()
            self.register_buffer("value", value)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.value.expand_as(x)

    draft_head.ln_f = _ConstantNorm(bad_hidden)

    records: list[tuple[int, int, int]] = []
    original_truncate = KVCache.truncate

    def recording_truncate(self, lengths):
        original_truncate(self, lengths)
        records.append(
            (self.n_layer, self.head_dim, int(self.length[0].item()))
        )

    monkeypatch.setattr(KVCache, "truncate", recording_truncate)
    result = eagle_generate(
        target, draft_head, idx, 16, draft_tokens=5, temperature=0.0
    )

    assert result["tokens"] == expected
    assert result["accepted"] == 0
    expected_len = idx.shape[1] + len(result["tokens"]) - 1
    target_key = (
        target.cfg.n_layer,
        target.cfg.n_embd // target.cfg.n_head,
    )
    draft_key = (
        draft_head.n_layer,
        draft_head.n_embd // draft_head.n_head,
    )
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
    assert draft_lengths[-1] == expected_len - 1
    assert all(
        idx.shape[1] <= length <= idx.shape[1] + 16
        for length in target_lengths
    )
    assert all(
        idx.shape[1] - 1 <= length <= idx.shape[1] + 15
        for length in draft_lengths
    )


def test_eagle_cached_forwards_start_at_cache_length(
    target: GPT, draft_head: EagleDraftHead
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
    handle_draft = draft_head.register_forward_pre_hook(
        make_hook("draft"), with_kwargs=True
    )
    try:
        result = eagle_generate(
            target, draft_head, idx, 16, draft_tokens=5, temperature=0.0
        )
    finally:
        handle_target.remove()
        handle_draft.remove()

    expected = target.generate(idx, 16, temperature=0)[0, 5:].tolist()
    assert result["tokens"] == expected
    assert calls[0] == ("target", 0, 5)
    assert calls[1] == ("draft", 0, 4)
    assert any(name == "target" and length > 1 for name, _, length in calls)
    assert any(name == "draft" and length == 1 for name, _, length in calls)


def test_draft_head_loss_and_training_smoke() -> None:
    cfg = ModelConfig(
        vocab_size=64,
        block_size=32,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )
    target = _make_model(cfg, seed=0)
    for param in target.parameters():
        param.requires_grad_(False)
    head = _make_draft_head(n_embd=32, n_head=2, n_layer=1, block_size=32, seed=2)
    torch.manual_seed(7)
    tokens = torch.randint(0, 64, (4, 16), dtype=torch.long)
    hidden = collect_hidden_states(target, tokens, batch_size=2)
    assert hidden.shape == (4, 16, 32)
    assert torch.isfinite(hidden).all()

    out = draft_head_loss(head, target, hidden, tokens, reg_weight=0.1)
    assert torch.isfinite(out["loss"])
    assert float(out["loss"].item()) > 0.0
    assert 0.0 <= float(out["token_accuracy"].item()) <= 1.0
    assert float(out["hidden_mse"].item()) >= 0.0
    out_kl = draft_head_loss(
        head, target, hidden, tokens, reg_weight=0.1, kl_weight=0.5
    )
    assert torch.isfinite(out_kl["loss"])
    assert float(out_kl["kl_loss"].item()) >= 0.0
    assert float(out_kl["loss"].item()) >= float(out["loss"].item())
    out["loss"].backward()
    grads = [p.grad for p in head.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)

    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-2)
    initial = float(out["loss"].item())
    for _ in range(10):
        optimizer.zero_grad(set_to_none=True)
        step_out = draft_head_loss(head, target, hidden, tokens, reg_weight=0.1)
        step_out["loss"].backward()
        optimizer.step()
    final = float(
        draft_head_loss(head, target, hidden, tokens, reg_weight=0.1)["loss"].item()
    )
    assert final < initial


def test_sample_sequences(tmp_path) -> None:
    path = tmp_path / "tokens.bin"
    data = np.arange(1000, dtype=np.uint16)
    data.tofile(path)
    first = sample_sequences(path, num_sequences=8, seq_len=16, seed=123)
    second = sample_sequences(path, num_sequences=8, seq_len=16, seed=123)
    assert first.shape == (8, 16)
    assert torch.equal(first, second)
    assert int(first.min().item()) >= 0
    assert int(first.max().item()) < 1000
    with pytest.raises(ValueError):
        sample_sequences(path, num_sequences=0, seq_len=16)
    with pytest.raises(FileNotFoundError):
        sample_sequences(tmp_path / "missing.bin", num_sequences=1, seq_len=16)


def test_save_load_draft_checkpoint(tmp_path) -> None:
    cfg = ModelConfig(
        vocab_size=64,
        block_size=32,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )
    target = _make_model(cfg, seed=0)
    head = _make_draft_head(n_embd=32, n_head=2, n_layer=1, block_size=32, seed=4)
    path = tmp_path / "eagle_draft.pt"
    save_draft_checkpoint(
        path,
        head,
        target,
        {"epochs": 1, "best_val_loss": 1.0},
        "target.pt",
    )
    loaded, ckpt = load_draft_checkpoint(path, device="cpu")
    assert ckpt["config"] == head.config_dict()
    assert ckpt["training"]["epochs"] == 1
    hidden = torch.randn(1, 5, 32)
    embeds = torch.randn(1, 5, 32)
    assert torch.allclose(head(hidden, embeds), loaded(hidden, embeds), atol=1e-6)


def test_benchmark_eagle_smoke(
    target: GPT, draft_head: EagleDraftHead
) -> None:
    idx = _prompt(5, seed=105)
    result = benchmark_eagle(
        target,
        draft_head,
        [idx],
        torch.device("cpu"),
        draft_tokens=3,
        max_new_tokens=4,
        k_values=(2, 3),
        iters=1,
        warmup=0,
    )
    assert result["target_only"]["tokens_per_sec"] > 0.0
    assert result["eagle"]["draft_tokens"] == 3
    assert result["eagle"]["outputs_match"] is True
    assert len(result["eagle_k_sweep"]) == 2
    assert result["draft_model_speculative"]["available"] is False
