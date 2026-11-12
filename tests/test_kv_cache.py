import pytest
import torch

from tiny_llm.config import ModelConfig
from tiny_llm.kv_cache import KVCache, decode_step, generate_cached, prefill
from tiny_llm.model import GPT


@pytest.fixture
def cfg():
    return ModelConfig(
        vocab_size=64,
        block_size=32,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )


@pytest.fixture
def model(cfg):
    torch.manual_seed(0)
    m = GPT(cfg)
    m.eval()
    return m


def test_prefill_matches_uncached_logits(model, cfg):
    torch.manual_seed(1)
    idx = torch.randint(0, cfg.vocab_size, (2, 12))
    uncached_logits, _ = model(idx)

    cache = KVCache.for_model(model, max_len=cfg.block_size, batch_size=2)
    cached_logits, _ = model(idx, cache=cache)
    assert torch.allclose(cached_logits, uncached_logits, atol=1e-4)
    assert cache.length.tolist() == [12, 12]

    cache2 = KVCache.for_model(model, max_len=cfg.block_size, batch_size=2)
    last_logits = prefill(model, idx, cache2)
    assert last_logits.shape == (2, cfg.vocab_size)
    assert torch.allclose(last_logits, uncached_logits[:, -1, :], atol=1e-4)
    assert cache2.length.tolist() == [12, 12]


def test_step_by_step_decode_matches_uncached(model, cfg):
    torch.manual_seed(2)
    idx = torch.randint(0, cfg.vocab_size, (2, 10))
    cache = KVCache.for_model(model, max_len=cfg.block_size, batch_size=2)

    logits = prefill(model, idx[:, :5], cache)
    uncached_logits, _ = model(idx[:, :5])
    assert torch.allclose(logits, uncached_logits[:, -1, :], atol=1e-4)
    assert cache.length.tolist() == [5, 5]

    for t in range(5, 10):
        step_logits = decode_step(model, idx[:, t], cache)
        uncached_logits, _ = model(idx[:, : t + 1])
        assert step_logits.shape == (2, cfg.vocab_size)
        assert torch.allclose(step_logits, uncached_logits[:, -1, :], atol=1e-4)
        assert cache.length.tolist() == [t + 1, t + 1]


@pytest.mark.parametrize("batch_size", [1, 2])
def test_generate_cached_matches_generate_greedy(model, cfg, batch_size):
    torch.manual_seed(3)
    idx = torch.randint(0, cfg.vocab_size, (batch_size, 5))
    expected = model.generate(idx, max_new_tokens=20, temperature=0.0)
    actual = generate_cached(model, idx, max_new_tokens=20, temperature=0.0)
    assert actual.shape == (batch_size, 25)
    assert torch.equal(actual, expected)


def test_batched_variable_length_decode(model, cfg):
    torch.manual_seed(4)
    prompt_a = torch.randint(0, cfg.vocab_size, (1, 7))
    prompt_b = torch.randint(0, cfg.vocab_size, (1, 4))
    ref_a = model.generate(prompt_a, max_new_tokens=11, temperature=0.0)
    ref_b = model.generate(prompt_b, max_new_tokens=11, temperature=0.0)

    cache_a = KVCache.for_model(model, max_len=cfg.block_size, batch_size=1)
    cache_b = KVCache.for_model(model, max_len=cfg.block_size, batch_size=1)
    logits_a = prefill(model, prompt_a, cache_a)
    logits_b = prefill(model, prompt_b, cache_b)

    batch_cache = KVCache.for_model(model, max_len=cfg.block_size, batch_size=2)
    batch_cache.copy_row(0, cache_a, 0)
    batch_cache.copy_row(1, cache_b, 0)
    assert batch_cache.length.tolist() == [7, 4]

    tokens = torch.cat(
        [torch.argmax(logits_a, dim=-1), torch.argmax(logits_b, dim=-1)], dim=0
    )
    out_a = [int(tokens[0].item())]
    out_b = [int(tokens[1].item())]
    for _ in range(10):
        logits = decode_step(model, tokens, batch_cache)
        tokens = torch.argmax(logits, dim=-1)
        out_a.append(int(tokens[0].item()))
        out_b.append(int(tokens[1].item()))

    assert batch_cache.length.tolist() == [17, 14]
    assert out_a == ref_a[0, 7:].tolist()
    assert out_b == ref_b[0, 4:].tolist()


def test_kv_cache_reset_truncate_memory_bytes_for_model(model, cfg):
    cache = KVCache.for_model(model, max_len=16, batch_size=3)
    head_dim = cfg.n_embd // cfg.n_head
    assert cache.n_layer == cfg.n_layer
    assert cache.n_head == cfg.n_head
    assert cache.head_dim == head_dim
    assert cache.max_len == 16
    assert cache.batch_size == 3
    assert len(cache.k) == cfg.n_layer
    assert len(cache.v) == cfg.n_layer
    assert cache.k[0].shape == (3, cfg.n_head, 16, head_dim)
    assert cache.v[0].shape == (3, cfg.n_head, 16, head_dim)
    assert cache.length.shape == (3,)
    assert cache.length.dtype == torch.long
    assert cache.length.tolist() == [0, 0, 0]
    expected_bytes = 2 * cfg.n_layer * 3 * cfg.n_head * 16 * head_dim * 4
    assert cache.memory_bytes() == expected_bytes

    half = KVCache(
        cfg.n_layer, cfg.n_head, head_dim, 16, batch_size=3, dtype=torch.float16
    )
    assert half.memory_bytes() == expected_bytes // 2
    assert half.k[0].dtype == torch.float16

    default_cache = KVCache.for_model(model)
    assert default_cache.max_len == cfg.block_size
    assert default_cache.batch_size == 1
    assert default_cache.device == torch.device("cpu")
    assert default_cache.dtype == torch.float32

    double_model = GPT(cfg).double().eval()
    double_cache = KVCache.for_model(double_model, batch_size=2)
    assert double_cache.dtype == torch.float64
    assert double_cache.k[0].dtype == torch.float64
    assert double_cache.batch_size == 2

    explicit_cache = KVCache.for_model(
        model, max_len=8, batch_size=2, device="cpu", dtype=torch.float16
    )
    assert explicit_cache.max_len == 8
    assert explicit_cache.batch_size == 2
    assert explicit_cache.device == torch.device("cpu")
    assert explicit_cache.dtype == torch.float16

    cache.length.copy_(torch.tensor([5, 7, 9]))
    cache.reset(1)
    assert cache.length.tolist() == [5, 0, 9]
    cache.reset([0, 2])
    assert cache.length.tolist() == [0, 0, 0]
    cache.length.copy_(torch.tensor([3, 4, 5]))
    cache.reset(torch.tensor([2]))
    assert cache.length.tolist() == [3, 4, 0]
    cache.reset()
    assert cache.length.tolist() == [0, 0, 0]

    cache.length.copy_(torch.tensor([10, 12, 14]))
    cache.truncate([4, 5, 6])
    assert cache.length.tolist() == [4, 5, 6]
    cache.truncate(torch.tensor([1, 2, 3]))
    assert cache.length.tolist() == [1, 2, 3]
    cache.truncate(2)
    assert cache.length.tolist() == [2, 2, 2]
    with pytest.raises(ValueError):
        cache.truncate([0, 0, 17])
    with pytest.raises(ValueError):
        cache.truncate([-1, 0, 0])
    with pytest.raises(ValueError):
        cache.truncate([1, 2])
    with pytest.raises(ValueError):
        cache.copy_row(3, cache)


def test_cache_reset_and_truncate_reuse(model, cfg):
    torch.manual_seed(11)
    idx1 = torch.randint(0, cfg.vocab_size, (1, 6))
    idx2 = torch.randint(0, cfg.vocab_size, (1, 4))
    cache = KVCache.for_model(model, max_len=cfg.block_size, batch_size=1)
    prefill(model, idx1, cache)
    assert cache.length.tolist() == [6]
    cache.reset()
    logits2 = prefill(model, idx2, cache)
    assert cache.length.tolist() == [4]
    uncached2, _ = model(idx2)
    assert torch.allclose(logits2, uncached2[:, -1, :], atol=1e-4)

    cache2 = KVCache.for_model(model, max_len=cfg.block_size, batch_size=1)
    prefill(model, idx1, cache2)
    cache2.truncate([3])
    step_logits = decode_step(model, idx1[:, 3], cache2)
    uncached, _ = model(idx1[:, :4])
    assert torch.allclose(step_logits, uncached[:, -1, :], atol=1e-4)
    assert cache2.length.tolist() == [4]


def test_exceeding_block_size_raises(model, cfg):
    torch.manual_seed(5)
    prompt = torch.randint(0, cfg.vocab_size, (1, 5))
    with pytest.raises(ValueError):
        generate_cached(
            model, prompt, max_new_tokens=cfg.block_size - 5 + 1, temperature=0.0
        )
    with pytest.raises(ValueError):
        generate_cached(model, prompt, max_new_tokens=cfg.block_size, temperature=0.0)

    cache = KVCache.for_model(model, max_len=cfg.block_size, batch_size=1)
    prefill(model, prompt, cache)
    cache.length.fill_(cfg.block_size)
    with pytest.raises(ValueError):
        decode_step(model, prompt[:, 0], cache)

    prompt6 = torch.randint(0, cfg.vocab_size, (1, 6))
    small_cache = KVCache.for_model(model, max_len=6, batch_size=1)
    prefill(model, prompt6, small_cache)
    with pytest.raises(ValueError):
        decode_step(model, prompt6[:, 0], small_cache)

    too_long = torch.randint(0, cfg.vocab_size, (1, cfg.block_size + 1))
    with pytest.raises(ValueError):
        prefill(model, too_long, cache)

    fresh_cache = KVCache.for_model(model, max_len=cfg.block_size, batch_size=1)
    with pytest.raises(ValueError):
        model(
            prompt,
            cache=fresh_cache,
            positions=torch.full((1, 5), cfg.block_size, dtype=torch.long),
        )
    with pytest.raises(ValueError):
        model(
            prompt,
            cache=fresh_cache,
            positions=torch.full((1, 5), -1, dtype=torch.long),
        )
    with pytest.raises(ValueError):
        model(prompt, positions=torch.arange(5).expand(1, 5))


def test_sampling_paths_run(model, cfg):
    torch.manual_seed(6)
    idx = torch.randint(0, cfg.vocab_size, (2, 5))
    option_sets = [
        {"temperature": 1.0},
        {"temperature": 0.7, "top_k": 10},
        {"temperature": 0.7, "top_p": 0.9},
        {"temperature": 0.7, "top_k": 10, "top_p": 0.9},
        {"temperature": 0.0},
        {"temperature": -1.0},
    ]
    for kwargs in option_sets:
        out = generate_cached(model, idx, max_new_tokens=6, **kwargs)
        assert out.shape == (2, 11)
        assert torch.equal(out[:, :5], idx)
        assert out.min() >= 0 and out.max() < cfg.vocab_size

    greedy = generate_cached(model, idx, max_new_tokens=6, temperature=0.0)
    greedy_with_filters = generate_cached(
        model, idx, max_new_tokens=6, temperature=0.0, top_k=5, top_p=0.5
    )
    assert torch.equal(greedy, greedy_with_filters)
    top_p_zero = generate_cached(
        model, idx, max_new_tokens=6, temperature=1.0, top_p=0.0
    )
    assert torch.equal(greedy, top_p_zero)

    zero = generate_cached(model, idx, max_new_tokens=0, temperature=0.0)
    assert torch.equal(zero, idx)

    torch.manual_seed(7)
    a = generate_cached(
        model, idx, max_new_tokens=6, temperature=0.8, top_k=10, top_p=0.9
    )
    torch.manual_seed(7)
    b = generate_cached(
        model, idx, max_new_tokens=6, temperature=0.8, top_k=10, top_p=0.9
    )
    assert torch.equal(a, b)


def test_eos_handling(model, cfg):
    torch.manual_seed(8)
    idx = torch.randint(0, cfg.vocab_size, (2, 5))

    zero_model = GPT(cfg)
    with torch.no_grad():
        for param in zero_model.parameters():
            param.zero_()
    zero_model.eval()
    out = generate_cached(
        zero_model, idx, max_new_tokens=4, temperature=0.0, eos_id=0
    )
    assert out.shape == (2, 6)
    assert torch.equal(out[:, :5], idx)
    assert torch.equal(out[:, 5:], torch.zeros(2, 1, dtype=torch.long))

    greedy = generate_cached(model, idx, max_new_tokens=6, temperature=0.0)
    used = set(greedy[:, 5:].flatten().tolist())
    unused_eos = next(t for t in range(cfg.vocab_size) if t not in used)
    out_unused = generate_cached(
        model, idx, max_new_tokens=6, temperature=0.0, eos_id=unused_eos
    )
    assert torch.equal(out_unused, greedy)

    eos = int(greedy[0, 5].item())
    out_eos = generate_cached(
        model, idx, max_new_tokens=6, temperature=0.0, eos_id=eos
    )
    assert torch.equal(out_eos[:, :5], idx)
    assert out_eos[0, 5].item() == eos
    assert torch.all(out_eos[0, 5:] == eos)
    row1 = out_eos[1, 5:].tolist()
    if eos in row1:
        first = row1.index(eos)
        assert all(t == eos for t in row1[first:])
        assert out_eos.shape[1] == 5 + first + 1
    else:
        assert out_eos.shape[1] == 5 + 6
        assert row1 == greedy[1, 5:].tolist()

    torch.manual_seed(9)
    sampled = generate_cached(
        model,
        idx,
        max_new_tokens=8,
        temperature=0.8,
        top_k=10,
        top_p=0.9,
        eos_id=0,
    )
    assert torch.equal(sampled[:, :5], idx)
    for row in range(2):
        tokens = sampled[row, 5:].tolist()
        if 0 in tokens:
            first = tokens.index(0)
            assert all(t == 0 for t in tokens[first:])


def test_model_forward_cache_positions_and_loss(model, cfg):
    torch.manual_seed(10)
    idx = torch.randint(0, cfg.vocab_size, (2, 6))
    cache_a = KVCache.for_model(model, max_len=cfg.block_size, batch_size=2)
    logits_a, loss_a = model(idx, cache=cache_a)
    assert loss_a is None
    cache_b = KVCache.for_model(model, max_len=cfg.block_size, batch_size=2)
    positions = torch.arange(6).expand(2, 6)
    logits_b, _ = model(idx, cache=cache_b, positions=positions)
    assert torch.allclose(logits_a, logits_b, atol=1e-6)
    assert cache_a.length.tolist() == [6, 6]

    cache_c = KVCache.for_model(model, max_len=cfg.block_size, batch_size=2)
    logits_c, loss_c = model(idx, targets=idx, cache=cache_c)
    assert loss_c is not None and torch.isfinite(loss_c)
    assert torch.allclose(logits_c, logits_a, atol=1e-6)


def test_attention_and_block_accept_cache(model, cfg):
    torch.manual_seed(12)
    x = torch.randn(2, 4, cfg.n_embd)
    positions = torch.arange(4).expand(2, 4)

    cache = KVCache.for_model(model, max_len=cfg.block_size, batch_size=2)
    attn_out = model.blocks[0].attn(x, cache=cache, layer_idx=0, positions=positions)
    assert attn_out.shape == x.shape
    assert cache.length.tolist() == [4, 4]

    cache2 = KVCache.for_model(model, max_len=cfg.block_size, batch_size=2)
    block_out = model.blocks[0](x, cache=cache2, layer_idx=0, positions=positions)
    assert block_out.shape == x.shape
    assert cache2.length.tolist() == [4, 4]


def test_prefill_decode_step_validation(model, cfg):
    idx = torch.randint(0, cfg.vocab_size, (2, 5))
    cache1 = KVCache.for_model(model, max_len=cfg.block_size, batch_size=1)
    with pytest.raises(ValueError):
        prefill(model, idx, cache1)
    with pytest.raises(ValueError):
        decode_step(model, idx[0], cache1)
    cache2 = KVCache.for_model(model, max_len=cfg.block_size, batch_size=2)
    with pytest.raises(ValueError):
        prefill(model, idx[0], cache2)
    with pytest.raises(ValueError):
        decode_step(model, idx, cache2)
    with pytest.raises(ValueError):
        prefill(model, idx[:, :0], cache2)
    with pytest.raises(ValueError):
        generate_cached(model, idx[0], max_new_tokens=3)
