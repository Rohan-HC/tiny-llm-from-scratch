"""Tests for the Phase 4 continuous batching engine and HTTP server."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import pytest
import torch

from tiny_llm.config import ModelConfig
from tiny_llm.model import GPT
from tiny_llm.server import (
    ContinuousBatchEngine,
    make_server,
    sample_next_token,
)
from tiny_llm.tokenizer import BPETokenizer

TEXT = (
    "the quick brown fox jumps over the lazy dog. "
    "hello world, this is a tiny language model test. "
    "pack my box with five dozen liquor jugs. "
    "the rain in spain falls mainly on the plain. "
) * 4

PROMPTS = [
    "the quick brown fox",
    "hello world",
    "the rain in spain",
    "pack my box",
    "tiny language model",
]
MAX_NEW = [4, 6, 8, 5, 10]


@pytest.fixture(scope="module")
def tokenizer():
    return BPETokenizer.train(TEXT, vocab_size=300)


@pytest.fixture(scope="module")
def model(tokenizer):
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=32,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )
    return GPT(cfg).eval()


@pytest.fixture
def engine(model, tokenizer):
    eng = ContinuousBatchEngine(
        model, tokenizer, max_batch_size=2, device="cpu", seed=1337
    )
    eng.start()
    yield eng
    eng.stop()


@pytest.fixture
def http_server(model, tokenizer):
    eng = ContinuousBatchEngine(
        model, tokenizer, max_batch_size=2, device="cpu", seed=1337
    )
    eng.start()
    server = make_server(eng, tokenizer, host="127.0.0.1", port=0)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    host, port = server.server_address[:2]
    base = f"http://{host}:{port}"
    yield base, eng, server, thread
    server.shutdown()
    thread.join(timeout=5)
    server.server_close()
    eng.stop()


def _greedy_tokens(model, tokenizer, prompt, max_new_tokens):
    ids = tokenizer.encode(prompt)
    out = model.generate(
        torch.tensor([ids], dtype=torch.long),
        max_new_tokens,
        temperature=0.0,
    )
    return out[0, len(ids) :].tolist()


def _wait_done(requests, timeout=30.0):
    for request in requests:
        assert request.done.wait(timeout=timeout), (
            f"request {request.id} did not finish"
        )


def _drain_stream(request):
    pieces = []
    while True:
        item = request.token_queue.get(timeout=5.0)
        pieces.append(item)
        if item is None:
            break
    return pieces


def _get_json(url):
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _post_raw(url, raw: bytes, content_type="application/json"):
    req = urllib.request.Request(
        url,
        data=raw,
        headers={"Content-Type": content_type},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _post_json(url, payload):
    return _post_raw(url, json.dumps(payload).encode("utf-8"))


def test_greedy_batched_matches_generate(engine, model, tokenizer):
    requests = [
        engine.submit(
            prompt,
            max_new_tokens=max_new,
            temperature=0.0,
            stream=False,
        )
        for prompt, max_new in zip(PROMPTS, MAX_NEW)
    ]
    _wait_done(requests)

    total_tokens = 0
    for request, prompt, max_new in zip(requests, PROMPTS, MAX_NEW):
        expected = _greedy_tokens(model, tokenizer, prompt, max_new)
        assert tokenizer.special_to_id["<|endoftext|>"] not in expected
        assert request.error is None
        assert request.output_ids == expected
        assert request.result == {
            "text": tokenizer.decode(expected),
            "prompt_tokens": len(tokenizer.encode(prompt)),
            "completion_tokens": max_new,
            "finish_reason": "length",
        }
        total_tokens += max_new

    stats = engine.stats()
    assert stats == {
        "requests_completed": len(requests),
        "tokens_generated": total_tokens,
        "active_requests": 0,
        "pending_requests": 0,
        "max_batch_size": 2,
    }
    assert engine.cache.length.tolist() == [0, 0]


def test_streaming_delivers_tokens_and_sentinel(engine, model, tokenizer):
    requests = [
        engine.submit(
            PROMPTS[0],
            max_new_tokens=6,
            temperature=0.0,
            stream=True,
        ),
        engine.submit(
            PROMPTS[1],
            max_new_tokens=9,
            temperature=0.0,
            stream=True,
        ),
    ]
    _wait_done(requests)

    for request, prompt, max_new in zip(
        requests, [PROMPTS[0], PROMPTS[1]], [6, 9]
    ):
        expected = _greedy_tokens(model, tokenizer, prompt, max_new)
        pieces = _drain_stream(request)
        assert pieces[-1] is None
        assert all(isinstance(piece, str) for piece in pieces[:-1])
        assert len(pieces) - 1 == max_new
        assert "".join(pieces[:-1]) == tokenizer.decode(expected)
        assert request.result["text"] == tokenizer.decode(expected)
        assert request.token_queue.empty()


def test_submit_validation(engine, tokenizer):
    with pytest.raises(ValueError):
        engine.submit("hello world", max_new_tokens=0)
    with pytest.raises(ValueError):
        engine.submit("hello world", max_new_tokens=-3)
    with pytest.raises(ValueError):
        engine.submit("", max_new_tokens=4)
    with pytest.raises(ValueError):
        engine.submit("the quick brown fox " * 10, max_new_tokens=4)

    prompt = "the quick brown fox jumps over the lazy dog."
    prompt_len = len(tokenizer.encode(prompt))
    assert prompt_len == 25
    boundary = engine.submit(
        prompt,
        max_new_tokens=32 - prompt_len,
        temperature=0.0,
    )
    _wait_done([boundary])
    assert boundary.error is None
    assert boundary.result["completion_tokens"] == 32 - prompt_len
    assert boundary.result["finish_reason"] == "length"


def test_sampling_seed_reproducible_and_top_k_one(model, tokenizer):
    def run(seed, **kwargs):
        eng = ContinuousBatchEngine(
            model, tokenizer, max_batch_size=1, device="cpu", seed=seed
        )
        eng.start()
        try:
            request = eng.submit("hello world", **kwargs)
            _wait_done([request])
            return request
        finally:
            eng.stop()

    first = run(42, max_new_tokens=8, temperature=0.8, top_k=50, top_p=0.95)
    second = run(42, max_new_tokens=8, temperature=0.8, top_k=50, top_p=0.95)
    assert first.error is None and second.error is None
    assert first.output_ids == second.output_ids
    assert first.result["text"] == second.result["text"]
    assert 1 <= first.result["completion_tokens"] <= 8

    greedy = run(42, max_new_tokens=8, temperature=0.0)
    top_k_one = run(7, max_new_tokens=8, temperature=1.0, top_k=1, top_p=None)
    assert top_k_one.output_ids == greedy.output_ids


def test_eos_stops_generation(model, tokenizer):
    first_token = _greedy_tokens(model, tokenizer, "hello world", 1)[0]
    eng = ContinuousBatchEngine(
        model,
        tokenizer,
        max_batch_size=2,
        device="cpu",
        eos_id=first_token,
        seed=1337,
    )
    eng.start()
    try:
        request = eng.submit(
            "hello world", max_new_tokens=5, temperature=0.0, stream=True
        )
        _wait_done([request])
        assert request.error is None
        assert request.output_ids == [first_token]
        assert request.result == {
            "text": tokenizer.decode([first_token]),
            "prompt_tokens": len(tokenizer.encode("hello world")),
            "completion_tokens": 1,
            "finish_reason": "eos",
        }
        assert _drain_stream(request) == [
            tokenizer.decode([first_token]),
            None,
        ]
    finally:
        eng.stop()


def test_sample_next_token_semantics():
    logits = torch.tensor([1.0, 5.0, 3.0, 0.0])
    assert sample_next_token(logits, temperature=0.0) == 1
    assert sample_next_token(logits, temperature=-1.0) == 1
    assert sample_next_token(logits, temperature=1.0, top_k=1) == 1

    peaked = torch.tensor([10.0, 0.0, 0.0, 0.0])
    gen = torch.Generator().manual_seed(0)
    for _ in range(10):
        assert (
            sample_next_token(
                peaked, temperature=1.0, top_p=0.5, generator=gen
            )
            == 0
        )

    gen_a = torch.Generator().manual_seed(123)
    gen_b = torch.Generator().manual_seed(123)
    seq_a = [
        sample_next_token(
            logits, temperature=0.8, top_k=3, top_p=0.9, generator=gen_a
        )
        for _ in range(8)
    ]
    seq_b = [
        sample_next_token(
            logits, temperature=0.8, top_k=3, top_p=0.9, generator=gen_b
        )
        for _ in range(8)
    ]
    assert seq_a == seq_b
    assert all(token in (0, 1, 2) for token in seq_a)


def test_stop_joins_thread_and_aborts_pending(model, tokenizer):
    eng = ContinuousBatchEngine(
        model, tokenizer, max_batch_size=2, device="cpu", seed=1337
    )
    pending = eng.submit("hello world", max_new_tokens=4, temperature=0.0)
    eng.stop()
    assert pending.done.is_set()
    assert pending.error == "engine stopped"

    eng.start()
    request = eng.submit("hello world", max_new_tokens=4, temperature=0.0)
    _wait_done([request])
    eng.stop()
    assert not eng._thread.is_alive()
    eng.stop()
    assert not eng._thread.is_alive()


def test_http_health_and_stats(http_server):
    base, engine, _, _ = http_server
    status, health = _get_json(base + "/health")
    assert status == 200
    assert health == {"status": "ok", "max_batch_size": 2, "block_size": 32}

    status, stats = _get_json(base + "/stats")
    assert status == 200
    assert stats == {
        "requests_completed": 0,
        "tokens_generated": 0,
        "active_requests": 0,
        "pending_requests": 0,
        "max_batch_size": 2,
    }


def test_http_generate_non_streaming(http_server, model, tokenizer):
    base, engine, _, _ = http_server
    prompt = "the quick brown fox"
    max_new = 6
    status, body = _post_json(
        base + "/generate",
        {
            "prompt": prompt,
            "max_new_tokens": max_new,
            "temperature": 0.0,
            "stream": False,
        },
    )
    assert status == 200
    expected = _greedy_tokens(model, tokenizer, prompt, max_new)
    assert body == {
        "text": tokenizer.decode(expected),
        "prompt_tokens": len(tokenizer.encode(prompt)),
        "completion_tokens": max_new,
        "finish_reason": "length",
    }
    status, stats = _get_json(base + "/stats")
    assert status == 200
    assert stats["requests_completed"] == 1
    assert stats["tokens_generated"] == max_new


def test_http_generate_streaming_matches_non_streaming(
    http_server, model, tokenizer
):
    base, _, _, _ = http_server
    prompt = "hello world"
    max_new = 7
    payload = {
        "prompt": prompt,
        "max_new_tokens": max_new,
        "temperature": 0.0,
    }
    status, non_stream = _post_json(
        base + "/generate", {**payload, "stream": False}
    )
    assert status == 200

    req = urllib.request.Request(
        base + "/generate",
        data=json.dumps({**payload, "stream": True}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    events = []
    done_seen = False
    with urllib.request.urlopen(req, timeout=30) as resp:
        assert resp.status == 200
        content_type = resp.headers.get("Content-Type", "")
        assert content_type.startswith("text/event-stream")
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line:
                continue
            assert line.startswith("data: ")
            data = line[len("data: ") :]
            if data == "[DONE]":
                done_seen = True
                break
            events.append(json.loads(data))

    assert done_seen
    assert [event["index"] for event in events] == list(range(max_new))
    streamed = "".join(event["token"] for event in events)
    expected = tokenizer.decode(
        _greedy_tokens(model, tokenizer, prompt, max_new)
    )
    assert streamed == non_stream["text"] == expected


def test_http_invalid_requests(http_server):
    base, engine, _, _ = http_server
    url = base + "/generate"

    status, body = _post_raw(url, b"{not json")
    assert status == 400
    assert "error" in body

    status, body = _post_raw(url, b"[1, 2, 3]")
    assert status == 400
    assert "error" in body

    bad_payloads = [
        {"max_new_tokens": 4},
        {"prompt": 123},
        {"prompt": "hello world", "max_new_tokens": 0},
        {"prompt": "hello world", "max_new_tokens": "4"},
        {"prompt": "hello world", "temperature": "hot"},
        {"prompt": "hello world", "top_k": -1},
        {"prompt": "hello world", "top_p": 1.5},
        {"prompt": "hello world", "stream": "yes"},
        {"prompt": "the quick brown fox " * 10, "max_new_tokens": 4},
    ]
    for payload in bad_payloads:
        status, body = _post_json(url, payload)
        assert status == 400, payload
        assert "error" in body

    status, body = _get_json(base + "/nope")
    assert status == 404
    assert "error" in body

    status, body = _post_json(base + "/nope", {"prompt": "hello world"})
    assert status == 404
    assert "error" in body

    assert engine.stats()["requests_completed"] == 0
    assert engine.stats()["pending_requests"] == 0


def test_http_shutdown_cleanly(model, tokenizer):
    eng = ContinuousBatchEngine(
        model, tokenizer, max_batch_size=2, device="cpu", seed=1337
    )
    eng.start()
    server = make_server(eng, tokenizer, host="127.0.0.1", port=0)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    host, port = server.server_address[:2]
    status, health = _get_json(f"http://{host}:{port}/health")
    assert status == 200
    assert health["status"] == "ok"

    server.shutdown()
    thread.join(timeout=5)
    server.server_close()
    eng.stop()
    assert not thread.is_alive()
    assert not eng._thread.is_alive()
