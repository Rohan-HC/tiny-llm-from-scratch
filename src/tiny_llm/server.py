"""Continuous batching inference server for tiny-llm.

Run with ``python -m tiny_llm.server`` to serve a checkpoint over HTTP:

- ``GET /health``  -> server and model shape information.
- ``GET /stats``   -> engine counters.
- ``POST /generate`` -> JSON generation request, optionally streamed as SSE.
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import threading
from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import torch
import torch.nn.functional as F

from .generate import load_model
from .kv_cache import KVCache, decode_step, prefill
from .tokenizer import BPETokenizer
from .utils import resolve_device, set_seed

__all__ = [
    "GenerationRequest",
    "ContinuousBatchEngine",
    "TinyLLMHTTPServer",
    "make_server",
    "sample_next_token",
    "main",
]


@dataclass
class GenerationRequest:
    """One queued or in-flight generation request."""

    id: int
    prompt: str
    prompt_ids: list[int]
    max_new_tokens: int
    temperature: float
    top_k: int | None
    top_p: float | None
    stream: bool
    token_queue: queue.Queue = field(default_factory=queue.Queue)
    done: threading.Event = field(default_factory=threading.Event)
    result: dict | None = None
    error: str | None = None
    output_ids: list[int] = field(default_factory=list)
    _decoded_text: str = field(default="", repr=False)
    _last_token: int | None = field(default=None, repr=False)


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    generator: torch.Generator | None = None,
) -> int:
    """Sample one token id from ``logits`` using GPT.generate semantics."""
    logits = logits.float()
    if temperature <= 0:
        return int(torch.argmax(logits).item())
    logits = logits / temperature
    if top_k is not None and top_k > 0:
        k = min(int(top_k), logits.size(-1))
        kth = torch.topk(logits, k, dim=-1).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        sorted_remove = cum_probs > top_p
        sorted_remove[1:] = sorted_remove[:-1].clone()
        sorted_remove[0] = False
        remove = torch.zeros_like(sorted_remove)
        remove.scatter_(0, sorted_indices, sorted_remove)
        logits = logits.masked_fill(remove, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(next_token.item())


class ContinuousBatchEngine:
    """Schedules generation requests over a shared batched KV cache.

    Requests finish after ``max_new_tokens`` tokens or when they emit
    ``eos_id``, which defaults to the tokenizer's ``<|endoftext|>`` id; pass
    a negative id (for example ``-1``) to disable early EOS stopping.
    """

    def __init__(
        self,
        model,
        tokenizer,
        max_batch_size: int = 8,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
        eos_id: int | None = None,
        seed: int = 1337,
    ) -> None:
        if isinstance(max_batch_size, bool) or not isinstance(max_batch_size, int):
            raise ValueError("max_batch_size must be an integer")
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1")
        self.model = model
        self.tokenizer = tokenizer
        self.max_batch_size = max_batch_size
        self.block_size = int(model.cfg.block_size)
        self.device = torch.device(device)
        self.dtype = dtype
        if eos_id is None:
            eos_id = tokenizer.special_to_id.get("<|endoftext|>")
        self.eos_id = eos_id

        self.cache = KVCache.for_model(
            model,
            max_len=self.block_size,
            batch_size=self.max_batch_size,
            device=self.device,
            dtype=dtype,
        )
        self._prefill_cache = KVCache.for_model(
            model,
            max_len=self.block_size,
            batch_size=1,
            device=self.device,
            dtype=dtype,
        )
        self._generator = torch.Generator(device=self.device)
        self._generator.manual_seed(int(seed))

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending: deque[GenerationRequest] = deque()
        self._slots: list[GenerationRequest | None] = [None] * self.max_batch_size
        self._next_id = 0
        self._requests_completed = 0
        self._tokens_generated = 0
        self._stop = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start the background scheduler thread (idempotent)."""
        with self._cond:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop = False
            self._thread = threading.Thread(
                target=self._run,
                name="tiny-llm-batch-engine",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout: float | None = 5.0) -> None:
        """Stop the scheduler thread and fail any unfinished requests."""
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)
        if thread is None or not thread.is_alive():
            self._abort_unfinished("engine stopped")

    def submit(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_k: int | None = 50,
        top_p: float | None = 0.95,
        stream: bool = False,
    ) -> GenerationRequest:
        """Validate and enqueue a generation request."""
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a string")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
            raise ValueError("max_new_tokens must be an integer")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise ValueError("temperature must be a number")
        temperature = float(temperature)
        if not math.isfinite(temperature):
            raise ValueError("temperature must be finite")
        if top_k is not None:
            if isinstance(top_k, bool) or not isinstance(top_k, int):
                raise ValueError("top_k must be an integer or None")
            if top_k < 0:
                raise ValueError("top_k must be >= 0")
        if top_p is not None:
            if isinstance(top_p, bool) or not isinstance(top_p, (int, float)):
                raise ValueError("top_p must be a number or None")
            top_p = float(top_p)
            if not math.isfinite(top_p) or top_p <= 0.0 or top_p > 1.0:
                raise ValueError("top_p must be in (0, 1]")

        prompt_ids = self.tokenizer.encode(prompt)
        if not prompt_ids:
            raise ValueError("prompt must encode to at least one token")
        if len(prompt_ids) + max_new_tokens > self.block_size:
            raise ValueError(
                f"prompt tokens ({len(prompt_ids)}) + max_new_tokens "
                f"({max_new_tokens}) exceeds block_size ({self.block_size})"
            )

        with self._cond:
            if self._stop:
                raise RuntimeError("engine is stopped")
            request = GenerationRequest(
                id=self._next_id,
                prompt=prompt,
                prompt_ids=prompt_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                stream=bool(stream),
            )
            self._next_id += 1
            self._pending.append(request)
            self._cond.notify()
        return request

    def stats(self) -> dict:
        """Return a snapshot of engine counters."""
        with self._lock:
            return {
                "requests_completed": self._requests_completed,
                "tokens_generated": self._tokens_generated,
                "active_requests": sum(1 for r in self._slots if r is not None),
                "pending_requests": len(self._pending),
                "max_batch_size": self.max_batch_size,
            }

    def _run(self) -> None:
        fatal_error: str | None = None
        try:
            while True:
                with self._cond:
                    while (
                        not self._stop
                        and not self._pending
                        and not any(r is not None for r in self._slots)
                    ):
                        self._cond.wait()
                    if self._stop:
                        break
                    admitted = self._admit_locked()
                for slot, request in admitted:
                    self._prefill_request(slot, request)
                self._decode_iteration()
        except Exception as exc:  # pragma: no cover - defensive
            fatal_error = f"engine error: {exc}"
            with self._cond:
                self._stop = True
        finally:
            self._abort_unfinished(fatal_error or "engine stopped")

    def _admit_locked(self) -> list[tuple[int, GenerationRequest]]:
        admitted: list[tuple[int, GenerationRequest]] = []
        for slot in range(self.max_batch_size):
            if not self._pending:
                break
            if self._slots[slot] is None:
                request = self._pending.popleft()
                self._slots[slot] = request
                admitted.append((slot, request))
        return admitted

    def _prefill_request(self, slot: int, request: GenerationRequest) -> None:
        prompt_ids = torch.tensor(
            [request.prompt_ids], dtype=torch.long, device=self.device
        )
        self._prefill_cache.reset()
        logits = prefill(self.model, prompt_ids, self._prefill_cache)
        prompt_len = len(request.prompt_ids)
        for layer in range(len(self.cache.k)):
            self.cache.k[layer][slot, :, :prompt_len, :].copy_(
                self._prefill_cache.k[layer][0, :, :prompt_len, :]
            )
            self.cache.v[layer][slot, :, :prompt_len, :].copy_(
                self._prefill_cache.v[layer][0, :, :prompt_len, :]
            )
        self.cache.length[slot] = prompt_len

        token = self._sample(logits[0], request)
        self._record_token(request, token)
        if self._should_finish(request, token):
            reason = "eos" if self._is_eos(token) else "length"
            self._finish_request(slot, request, reason)
        else:
            request._last_token = token

    def _decode_iteration(self) -> None:
        active = [
            (slot, request)
            for slot, request in enumerate(self._slots)
            if request is not None
        ]
        if not active:
            return
        token_ids = torch.zeros(
            self.max_batch_size, dtype=torch.long, device=self.device
        )
        for slot, request in active:
            token_ids[slot] = request._last_token
        logits = decode_step(self.model, token_ids, self.cache)

        active_slots = {slot for slot, _ in active}
        inactive = [
            slot for slot in range(self.max_batch_size) if slot not in active_slots
        ]
        if inactive:
            self.cache.reset(rows=inactive)

        for slot, request in active:
            token = self._sample(logits[slot], request)
            self._record_token(request, token)
            if self._should_finish(request, token):
                reason = "eos" if self._is_eos(token) else "length"
                self._finish_request(slot, request, reason)
            else:
                request._last_token = token

    def _sample(self, logits: torch.Tensor, request: GenerationRequest) -> int:
        return sample_next_token(
            logits,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
            generator=self._generator,
        )

    def _is_eos(self, token: int) -> bool:
        return self.eos_id is not None and token == self.eos_id

    def _should_finish(self, request: GenerationRequest, token: int) -> bool:
        return (
            len(request.output_ids) >= request.max_new_tokens
            or self._is_eos(token)
        )

    def _record_token(self, request: GenerationRequest, token: int) -> None:
        request.output_ids.append(token)
        with self._lock:
            self._tokens_generated += 1
        if request.stream:
            full = self.tokenizer.decode(request.output_ids)
            previous = request._decoded_text
            if full.startswith(previous):
                piece = full[len(previous) :]
            else:
                piece = self.tokenizer.decode([token])
            request._decoded_text = full
            request.token_queue.put(piece)

    def _finish_request(
        self, slot: int, request: GenerationRequest, finish_reason: str
    ) -> None:
        text = self.tokenizer.decode(request.output_ids)
        if request.stream:
            request.token_queue.put(None)
        request.result = {
            "text": text,
            "prompt_tokens": len(request.prompt_ids),
            "completion_tokens": len(request.output_ids),
            "finish_reason": finish_reason,
        }
        self.cache.reset(rows=slot)
        with self._lock:
            self._slots[slot] = None
            self._requests_completed += 1
        request.done.set()

    def _abort_unfinished(self, message: str) -> None:
        with self._lock:
            unfinished = list(self._pending)
            self._pending.clear()
            for slot in range(self.max_batch_size):
                request = self._slots[slot]
                if request is not None:
                    unfinished.append(request)
                    self._slots[slot] = None
        self.cache.reset()
        for request in unfinished:
            if request.done.is_set():
                continue
            request.error = message
            if request.stream:
                request.token_queue.put(None)
            request.done.set()


class _TinyLLMRequestHandler(BaseHTTPRequestHandler):
    server_version = "TinyLLM/0.1"
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:
        return

    @property
    def engine(self) -> ContinuousBatchEngine:
        return self.server.engine

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()
        self.close_connection = True

    def _send_error_json(self, status: int, message: str) -> None:
        self._send_json(status, {"error": message})

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/health":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "max_batch_size": self.engine.max_batch_size,
                    "block_size": self.engine.block_size,
                },
            )
        elif path == "/stats":
            self._send_json(200, self.engine.stats())
        else:
            self._send_error_json(404, f"unknown path: {path}")

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path != "/generate":
            self._send_error_json(404, f"unknown path: {path}")
            return
        try:
            payload = self._read_json_body()
            params = _parse_generate_params(payload)
        except ValueError as exc:
            self._send_error_json(400, str(exc))
            return
        try:
            request = self.engine.submit(**params)
        except ValueError as exc:
            self._send_error_json(400, str(exc))
            return
        except RuntimeError as exc:
            self._send_error_json(503, str(exc))
            return
        if params["stream"]:
            self._stream_response(request)
        else:
            self._wait_and_respond(request)

    def _read_json_body(self) -> dict:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise ValueError("missing Content-Length header")
        try:
            length = int(raw_length)
        except ValueError:
            raise ValueError("invalid Content-Length header") from None
        if length <= 0:
            raise ValueError("request body must not be empty")
        if length > 10 * 1024 * 1024:
            raise ValueError("request body too large")
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid JSON: {exc}") from None
        if not isinstance(payload, dict):
            raise ValueError("request body must be a JSON object")
        return payload

    def _wait_and_respond(self, request: GenerationRequest) -> None:
        request.done.wait()
        if request.error is not None:
            self._send_error_json(500, request.error)
            return
        self._send_json(200, request.result)

    def _stream_response(self, request: GenerationRequest) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        index = 0
        try:
            while True:
                try:
                    item = request.token_queue.get(timeout=1.0)
                except queue.Empty:
                    if request.done.is_set():
                        break
                    continue
                if item is None:
                    break
                event = json.dumps({"token": item, "index": index})
                self.wfile.write(f"data: {event}\n\n".encode("utf-8"))
                self.wfile.flush()
                index += 1
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return


class TinyLLMHTTPServer(ThreadingHTTPServer):
    """Threading HTTP server carrying the engine and tokenizer."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, engine, tokenizer) -> None:
        self.engine = engine
        self.tokenizer = tokenizer
        super().__init__(server_address, _TinyLLMRequestHandler)


def make_server(
    engine: ContinuousBatchEngine,
    tokenizer: BPETokenizer,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> TinyLLMHTTPServer:
    """Create a ``TinyLLMHTTPServer`` bound to ``host:port``."""
    return TinyLLMHTTPServer((host, port), engine, tokenizer)


def _parse_generate_params(payload: dict) -> dict:
    if "prompt" not in payload:
        raise ValueError("missing required field: prompt")
    prompt = payload["prompt"]
    if not isinstance(prompt, str):
        raise ValueError("prompt must be a string")

    max_new_tokens = payload.get("max_new_tokens", 64)
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
        raise ValueError("max_new_tokens must be an integer")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")

    temperature = payload.get("temperature", 0.8)
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ValueError("temperature must be a number")
    temperature = float(temperature)
    if not math.isfinite(temperature):
        raise ValueError("temperature must be finite")

    top_k = payload.get("top_k", 50)
    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise ValueError("top_k must be an integer or null")
        if top_k < 0:
            raise ValueError("top_k must be >= 0")
        if top_k == 0:
            top_k = None

    top_p = payload.get("top_p", 0.95)
    if top_p is not None:
        if isinstance(top_p, bool) or not isinstance(top_p, (int, float)):
            raise ValueError("top_p must be a number or null")
        top_p = float(top_p)
        if not math.isfinite(top_p) or top_p <= 0.0 or top_p > 1.0:
            raise ValueError("top_p must be in (0, 1]")

    stream = payload.get("stream", False)
    if not isinstance(stream, bool):
        raise ValueError("stream must be a boolean")

    return {
        "prompt": prompt,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_k": top_k,
        "top_p": top_p,
        "stream": stream,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Serve a tiny-llm checkpoint with continuous batching."
    )
    parser.add_argument(
        "--checkpoint", default="checkpoints/phase2/clean/best.pt"
    )
    parser.add_argument("--tokenizer", default="data/phase2/tokenizer.json")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=1337)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    set_seed(args.seed)
    device = resolve_device(args.device)
    try:
        model, _ = load_model(args.checkpoint, device)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    tokenizer_path = Path(args.tokenizer)
    if not tokenizer_path.exists():
        raise SystemExit(f"error: tokenizer not found: {tokenizer_path}")
    try:
        tokenizer = BPETokenizer.load(tokenizer_path)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"error: failed to load tokenizer: {exc}") from None
    try:
        engine = ContinuousBatchEngine(
            model,
            tokenizer,
            max_batch_size=args.max_batch_size,
            device=device,
            dtype=next(model.parameters()).dtype,
            seed=args.seed,
        )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from None
    try:
        server = make_server(engine, tokenizer, host=args.host, port=args.port)
    except OSError as exc:
        engine.stop()
        raise SystemExit(
            f"error: could not bind {args.host}:{args.port}: {exc}"
        ) from None
    engine.start()
    host, port = server.server_address[:2]
    print(
        f"tiny-llm server listening on http://{host}:{port} "
        f"(max_batch_size={engine.max_batch_size}, block_size={engine.block_size})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
