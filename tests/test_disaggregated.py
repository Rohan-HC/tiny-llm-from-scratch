import multiprocessing as mp
import socket
import threading

import pytest
import torch
from multiprocessing.shared_memory import SharedMemory

from tiny_llm.config import ModelConfig
from tiny_llm.disaggregated import (
    colocated_worker_loop,
    decode_worker_loop,
    extend_model_block_size,
    kv_transfer_bytes,
    load_benchmark_model,
    pack_kv_cache,
    prefill_worker_loop,
    run_inprocess_disaggregated,
    run_inprocess_request,
    unpack_kv_cache,
)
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


def test_kv_transfer_bytes_matches_cache_memory(model):
    cache = KVCache.for_model(model, max_len=16, batch_size=1)
    assert kv_transfer_bytes(2, 1, 2, 16, 16, 4) == cache.memory_bytes()
    assert kv_transfer_bytes(2, 1, 2, 0, 16, 4) == 0
    with pytest.raises(ValueError):
        kv_transfer_bytes(2, 1, 2, -1, 16, 4)
    with pytest.raises(ValueError):
        kv_transfer_bytes(0, 1, 2, 4, 16, 4)


def test_pack_unpack_roundtrip(model, cfg):
    torch.manual_seed(1)
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))
    src = KVCache.for_model(model, max_len=cfg.block_size, batch_size=1)
    logits = prefill(model, prompt, src)
    payload, meta = pack_kv_cache(src)
    assert meta["length"] == 8
    assert payload.numel() * payload.element_size() == kv_transfer_bytes(
        2, 1, 2, 8, 16, 4
    )

    dst = KVCache.for_model(model, max_len=cfg.block_size, batch_size=1)
    unpack_kv_cache(payload, meta, dst)
    assert dst.length.tolist() == [8]
    for layer in range(cfg.n_layer):
        assert torch.equal(dst.k[layer][:, :, :8, :], src.k[layer][:, :, :8, :])
        assert torch.equal(dst.v[layer][:, :, :8, :], src.v[layer][:, :, :8, :])

    next_token = torch.argmax(logits, dim=-1)
    expected = decode_step(model, next_token, src)
    actual = decode_step(model, next_token, dst)
    assert torch.allclose(actual, expected, atol=1e-6)


def test_pack_unpack_uint8_payload_roundtrip(model, cfg):
    torch.manual_seed(2)
    prompt = torch.randint(0, cfg.vocab_size, (1, 6))
    src = KVCache.for_model(model, max_len=cfg.block_size, batch_size=1)
    prefill(model, prompt, src)
    payload, meta = pack_kv_cache(src)
    raw = torch.frombuffer(bytearray(payload.numpy().tobytes()), dtype=torch.uint8)
    dst = KVCache.for_model(model, max_len=cfg.block_size, batch_size=1)
    unpack_kv_cache(raw, meta, dst)
    assert dst.length.tolist() == [6]
    for layer in range(cfg.n_layer):
        assert torch.equal(dst.k[layer][:, :, :6, :], src.k[layer][:, :, :6, :])


def test_unpack_rejects_incompatible_payload(model, cfg):
    prompt = torch.randint(0, cfg.vocab_size, (1, 5))
    src = KVCache.for_model(model, max_len=cfg.block_size, batch_size=1)
    prefill(model, prompt, src)
    payload, meta = pack_kv_cache(src)
    dst = KVCache.for_model(model, max_len=cfg.block_size, batch_size=1)

    bad = dict(meta)
    bad["n_head"] = 4
    with pytest.raises(ValueError):
        unpack_kv_cache(payload, bad, dst)

    bad = dict(meta)
    bad["length"] = cfg.block_size + 1
    with pytest.raises(ValueError):
        unpack_kv_cache(payload, bad, dst)

    with pytest.raises(ValueError):
        unpack_kv_cache(payload[:-4], meta, dst)


def test_pack_rejects_unequal_row_lengths(model, cfg):
    cache = KVCache.for_model(model, max_len=cfg.block_size, batch_size=2)
    cache.length.copy_(torch.tensor([3, 5]))
    with pytest.raises(ValueError):
        pack_kv_cache(cache)
    payload, meta = pack_kv_cache(cache, length=3)
    assert meta["length"] == 3
    assert payload.numel() == 2 * cfg.n_layer * 2 * cfg.n_head * 3 * 16


def test_extend_model_block_size_preserves_short_logits(model, cfg):
    extended = extend_model_block_size(model, 64, seed=123)
    assert extended.cfg.block_size == 64
    torch.manual_seed(3)
    idx = torch.randint(0, cfg.vocab_size, (2, 12))
    with torch.no_grad():
        ref = model(idx)[0]
        out = extended(idx)[0]
    assert torch.equal(ref, out)
    old_rows = model.position_embedding.weight.shape[0]
    assert torch.equal(
        extended.position_embedding.weight[:old_rows],
        model.position_embedding.weight,
    )
    assert extended.position_embedding.weight[old_rows:].abs().sum() > 0
    with pytest.raises(ValueError):
        extend_model_block_size(model, cfg.block_size, seed=0)


def test_inprocess_disaggregated_matches_generate_cached(model, cfg):
    torch.manual_seed(4)
    prompt = torch.randint(0, cfg.vocab_size, (1, 9))
    max_new = 7
    expected = generate_cached(model, prompt, max_new_tokens=max_new, temperature=0.0)
    ref_tokens = expected[0, 9:].tolist()

    prefill_cache = KVCache.for_model(model, max_len=cfg.block_size, batch_size=1)
    decode_cache = KVCache.for_model(model, max_len=cfg.block_size, batch_size=1)
    result = run_inprocess_disaggregated(
        model, prefill_cache, decode_cache, prompt, max_new
    )
    assert result["tokens"] == ref_tokens
    assert result["first_token"] == ref_tokens[0]
    assert result["bytes"] == kv_transfer_bytes(2, 1, 2, 9, 16, 4)
    assert result["ttft_ms"] >= 0.0
    assert result["total_ms"] >= result["ttft_ms"]

    inproc = run_inprocess_request(model, prefill_cache, prompt, max_new)
    assert inproc["tokens"] == ref_tokens


def _run_thread_workers(model, cfg, transport, prompt, max_new):
    prefill_cache = KVCache.for_model(model, max_len=cfg.block_size, batch_size=1)
    decode_cache = KVCache.for_model(model, max_len=cfg.block_size, batch_size=1)
    p_parent, p_child = mp.Pipe()
    d_parent, d_child = mp.Pipe()
    kv_a, kv_b = mp.Pipe()
    max_bytes = kv_transfer_bytes(2, 1, 2, cfg.block_size, 16, 4)
    shm = SharedMemory(create=True, size=max_bytes)
    server = None
    client_sock = None
    server_sock = None
    if transport == "socket":
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        client_sock = socket.create_connection(("127.0.0.1", port), timeout=10)
        server_sock, _ = server.accept()
    prefill_thread = threading.Thread(
        target=prefill_worker_loop,
        args=(model, prefill_cache, p_child, kv_a, shm.buf, client_sock),
        daemon=True,
    )
    decode_thread = threading.Thread(
        target=decode_worker_loop,
        args=(model, decode_cache, d_child, kv_b, shm.buf, server_sock),
        daemon=True,
    )
    prefill_thread.start()
    decode_thread.start()
    try:
        d_parent.send(("prepare", 1, transport))
        p_parent.send(("request", 1, prompt, max_new, transport))
        first_msg = d_parent.recv()
        result_msg = d_parent.recv()
    finally:
        p_parent.send(("shutdown",))
        d_parent.send(("shutdown",))
        prefill_thread.join(timeout=10)
        decode_thread.join(timeout=10)
        for conn in (p_parent, p_child, d_parent, d_child, kv_a, kv_b):
            conn.close()
        if client_sock is not None:
            client_sock.close()
        if server_sock is not None:
            server_sock.close()
        if server is not None:
            server.close()
        shm.close()
        shm.unlink()
    assert not prefill_thread.is_alive()
    assert not decode_thread.is_alive()
    return first_msg, result_msg


@pytest.mark.parametrize("transport", ["shm", "pipe", "socket"])
def test_worker_loops_threads_match_greedy(model, cfg, transport):
    torch.manual_seed(5)
    prompt = torch.randint(0, cfg.vocab_size, (1, 10))
    max_new = 6
    expected = generate_cached(model, prompt, max_new_tokens=max_new, temperature=0.0)
    ref_tokens = expected[0, 10:].tolist()

    first_msg, result_msg = _run_thread_workers(
        model, cfg, transport, prompt, max_new
    )
    assert first_msg[0] == "first_token"
    assert first_msg[1] == 1
    assert first_msg[2] == ref_tokens[0]
    assert first_msg[3] == 10
    info = first_msg[4]
    assert info["bytes"] == kv_transfer_bytes(2, 1, 2, 10, 16, 4)
    assert info["transfer_ms"] >= 0.0
    assert info["unpack_ms"] >= 0.0
    assert result_msg[0] == "result"
    assert result_msg[1] == 1
    assert result_msg[2] == ref_tokens


def test_colocated_worker_loop_threads(model, cfg):
    torch.manual_seed(6)
    prompt = torch.randint(0, cfg.vocab_size, (1, 7))
    max_new = 5
    expected = generate_cached(model, prompt, max_new_tokens=max_new, temperature=0.0)
    ref_tokens = expected[0, 7:].tolist()

    cache = KVCache.for_model(model, max_len=cfg.block_size, batch_size=1)
    parent, child = mp.Pipe()
    thread = threading.Thread(
        target=colocated_worker_loop, args=(model, cache, child), daemon=True
    )
    thread.start()
    try:
        parent.send(("request", 1, prompt, max_new))
        first_msg = parent.recv()
        result_msg = parent.recv()
    finally:
        parent.send(("shutdown",))
        thread.join(timeout=10)
        parent.close()
        child.close()
    assert not thread.is_alive()
    assert first_msg[2] == ref_tokens[0]
    assert first_msg[4]["bytes"] == 0
    assert result_msg[2] == ref_tokens


def test_load_benchmark_model_extends_checkpoint():
    model, cfg, meta = load_benchmark_model(
        "checkpoints/phase2/clean/best.pt", min_block_size=288, seed=1234
    )
    assert meta["original_block_size"] == 128
    assert cfg.block_size == 288
    assert meta["extended"] is True
    original, orig_cfg, orig_meta = load_benchmark_model(
        "checkpoints/phase2/clean/best.pt", min_block_size=None
    )
    assert orig_meta["extended"] is False
    assert orig_cfg.block_size == 128
    torch.manual_seed(7)
    idx = torch.randint(0, cfg.vocab_size, (1, 32))
    with torch.no_grad():
        a = original(idx)[0]
        b = model(idx)[0]
    assert torch.equal(a, b)
