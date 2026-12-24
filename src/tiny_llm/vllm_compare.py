"""vLLM vs HuggingFace transformers benchmark for Phase 9.

Benchmarks ``Qwen/Qwen2.5-0.5B-Instruct`` with two backends: a real
HuggingFace transformers (PyTorch) baseline on Windows and an optional vLLM
run inside WSL Ubuntu. Reports throughput (tokens/s), TTFT, and latency
p50/p95 for both. If the WSL/vLLM side cannot run, the report records
``"vllm_ran": false`` and the exact blocker while keeping the real
transformers baseline.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path

import torch

from .utils import resolve_device, set_seed

__all__ = [
    "DEFAULT_MODEL_ID",
    "DEFAULT_PROMPTS",
    "VLLM_WORKER_SCRIPT",
    "benchmark_transformers",
    "build_parser",
    "check_wsl",
    "ensure_vllm_venv",
    "find_hf_snapshot",
    "main",
    "prepare_wsl_model",
    "run_vllm_compare",
    "run_vllm_in_wsl",
    "run_wsl",
    "windows_to_wsl_path",
    "wsl_to_windows_path",
]

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_PROMPTS = (
    "What is the capital of France?",
    "Name three primary colors.",
    "What is 12 multiplied by 7?",
    "Explain what a variable is in one sentence.",
    "List two planets in the solar system.",
    "What is the boiling point of water in Celsius?",
    "Give one reason the sky appears blue.",
    "What does the word photosynthesis mean?",
)


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = q * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return float(
        ordered[lower] + fraction * (ordered[upper] - ordered[lower])
    )


def _stats(values: list[float]) -> dict:
    if not values:
        return {
            "p50": None,
            "p95": None,
            "mean": None,
            "min": None,
            "max": None,
        }
    return {
        "p50": round(_percentile(values, 0.50), 3),
        "p95": round(_percentile(values, 0.95), 3),
        "mean": round(sum(values) / len(values), 3),
        "min": round(float(min(values)), 3),
        "max": round(float(max(values)), 3),
    }


def _summarize_timings(timings: list[dict], wall_s: float) -> dict:
    total_tokens = sum(
        int(timing.get("output_tokens", 0)) for timing in timings
    )
    ttfts = [
        float(timing["ttft_ms"])
        for timing in timings
        if timing.get("ttft_ms") is not None
    ]
    latencies = [float(timing["latency_ms"]) for timing in timings]
    return {
        "requests": len(timings),
        "total_output_tokens": total_tokens,
        "wall_s": round(wall_s, 4),
        "throughput_tok_s": (
            round(total_tokens / wall_s, 3) if wall_s > 0 else 0.0
        ),
        "ttft_ms": _stats(ttfts),
        "latency_ms": _stats(latencies),
        "per_request": timings,
    }


def _render_chat_prompt(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    apply_template = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_template):
        try:
            return apply_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass
    return prompt


def _sync(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def benchmark_transformers(
    model_id: str = DEFAULT_MODEL_ID,
    prompts: tuple[str, ...] | list[str] = DEFAULT_PROMPTS,
    max_new_tokens: int = 48,
    device: str = "auto",
    warmup: int = 1,
    seed: int = 1337,
    model=None,
    tokenizer=None,
    batched: bool = True,
) -> dict:
    """Benchmark greedy generation with a HuggingFace transformers model."""
    prompts = list(prompts)
    if not prompts:
        raise ValueError("prompts must not be empty")
    max_new_tokens = int(max_new_tokens)
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")
    set_seed(seed)
    load_s = 0.0
    dtype = None
    if model is None or tokenizer is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch_device = resolve_device(device)
        dtype = (
            torch.float16 if torch_device.type == "cuda" else torch.float32
        )
        start = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_id, dtype=dtype
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=dtype
            )
        model.to(torch_device)
        model.eval()
        load_s = time.perf_counter() - start
    else:
        torch_device = torch.device(
            device if device != "auto" else "cpu"
        )
    eos_token_id = getattr(tokenizer, "eos_token_id", None)

    def run_one(prompt: str) -> dict:
        rendered = _render_chat_prompt(tokenizer, prompt)
        encoded = tokenizer(rendered, return_tensors="pt")
        input_ids = encoded["input_ids"].to(torch_device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        else:
            attention_mask = attention_mask.to(torch_device)
        prompt_tokens = int(input_ids.shape[1])
        _sync(torch_device)
        start = time.perf_counter()
        generated: list[int] = []
        with torch.inference_mode():
            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=True,
            )
            past = output.past_key_values
            current = output.logits[:, -1, :].argmax(
                dim=-1, keepdim=True
            )
            _sync(torch_device)
            ttft = time.perf_counter() - start
            generated.append(int(current.item()))
            current_mask = attention_mask
            for _ in range(max_new_tokens - 1):
                if (
                    eos_token_id is not None
                    and generated[-1] == eos_token_id
                ):
                    break
                current_mask = torch.cat(
                    [
                        current_mask,
                        torch.ones(
                            (current_mask.shape[0], 1),
                            dtype=current_mask.dtype,
                            device=current_mask.device,
                        ),
                    ],
                    dim=1,
                )
                output = model(
                    input_ids=current,
                    past_key_values=past,
                    attention_mask=current_mask,
                    use_cache=True,
                )
                past = output.past_key_values
                current = output.logits[:, -1, :].argmax(
                    dim=-1, keepdim=True
                )
                generated.append(int(current.item()))
            _sync(torch_device)
            end = time.perf_counter()
        latency = end - start
        text = tokenizer.decode(generated, skip_special_tokens=True)
        return {
            "prompt_tokens": prompt_tokens,
            "output_tokens": len(generated),
            "ttft_ms": round(ttft * 1000.0, 3),
            "latency_ms": round(latency * 1000.0, 3),
            "tokens_per_s": (
                round(len(generated) / latency, 3)
                if latency > 0
                else 0.0
            ),
            "text": text,
        }

    for index in range(max(0, int(warmup))):
        run_one(prompts[index % len(prompts)])

    seq_timings: list[dict] = []
    seq_start = time.perf_counter()
    for index, prompt in enumerate(prompts):
        timing = run_one(prompt)
        timing["prompt_index"] = index
        seq_timings.append(timing)
    seq_wall = time.perf_counter() - seq_start
    sequential = _summarize_timings(seq_timings, seq_wall)

    batched_section = None
    if batched and len(prompts) > 1:
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = eos_token_id if eos_token_id is not None else 0
        encoded_list = [
            tokenizer(
                _render_chat_prompt(tokenizer, prompt),
                return_tensors="pt",
            )
            for prompt in prompts
        ]
        max_len = max(
            int(item["input_ids"].shape[1]) for item in encoded_list
        )
        id_rows = []
        mask_rows = []
        for item in encoded_list:
            ids = item["input_ids"]
            mask = item.get("attention_mask")
            if mask is None:
                mask = torch.ones_like(ids)
            pad_len = max_len - int(ids.shape[1])
            if pad_len > 0:
                ids = torch.cat(
                    [
                        torch.full(
                            (ids.shape[0], pad_len),
                            int(pad_id),
                            dtype=ids.dtype,
                        ),
                        ids,
                    ],
                    dim=1,
                )
                mask = torch.cat(
                    [
                        torch.zeros(
                            (mask.shape[0], pad_len), dtype=mask.dtype
                        ),
                        mask,
                    ],
                    dim=1,
                )
            id_rows.append(ids)
            mask_rows.append(mask)
        batch_ids = torch.cat(id_rows, dim=0).to(torch_device)
        batch_mask = torch.cat(mask_rows, dim=0).to(torch_device)
        _sync(torch_device)
        batch_start = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(
                input_ids=batch_ids,
                attention_mask=batch_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.0,
                pad_token_id=int(pad_id),
            )
        _sync(torch_device)
        batch_wall = time.perf_counter() - batch_start
        new_tokens = output[:, batch_ids.shape[1]:].tolist()
        total_output = 0
        for row in new_tokens:
            count = 0
            for token in row:
                count += 1
                if eos_token_id is not None and token == eos_token_id:
                    break
            total_output += count
        batched_section = {
            "requests": len(prompts),
            "total_output_tokens": total_output,
            "wall_s": round(batch_wall, 4),
            "throughput_tok_s": (
                round(total_output / batch_wall, 3)
                if batch_wall > 0
                else 0.0
            ),
            "max_new_tokens": max_new_tokens,
        }

    throughput = (
        batched_section["throughput_tok_s"]
        if batched_section is not None
        else sequential["throughput_tok_s"]
    )
    return {
        "ran": True,
        "model_id": model_id,
        "device": str(torch_device),
        "dtype": (
            str(dtype).replace("torch.", "") if dtype is not None else None
        ),
        "load_s": round(load_s, 4),
        "config": {
            "num_prompts": len(prompts),
            "max_new_tokens": max_new_tokens,
            "warmup": int(warmup),
            "seed": int(seed),
        },
        "sequential": sequential,
        "batched": batched_section,
        "throughput_tok_s": throughput,
        "ttft_ms": sequential["ttft_ms"],
        "latency_ms": sequential["latency_ms"],
    }


# --- WSL / vLLM orchestration ---------------------------------------------


def run_wsl(
    command: str,
    distro: str = "Ubuntu",
    timeout: float = 60.0,
) -> subprocess.CompletedProcess:
    """Run a bash command inside a WSL distribution."""
    return subprocess.run(
        ["wsl", "-d", str(distro), "--", "bash", "-lc", command],
        capture_output=True,
        text=True,
        timeout=float(timeout),
        encoding="utf-8",
        errors="replace",
    )


def windows_to_wsl_path(path: str | Path) -> str:
    """Convert a Windows path like ``C:\\x`` to ``/mnt/c/x``."""
    text = str(path)
    if text.startswith("/"):
        return text
    resolved = Path(text).resolve()
    drive = resolved.drive.rstrip(":")
    if not drive:
        return text.replace("\\", "/")
    rest = str(resolved)[len(resolved.drive):].replace("\\", "/")
    return f"/mnt/{drive.lower()}{rest}"


def wsl_to_windows_path(path: str) -> str:
    """Convert ``/mnt/c/x`` back to ``C:/x`` (used by tests)."""
    text = str(path)
    if text.startswith("/mnt/") and len(text) > 6:
        drive = text[5]
        rest = text[6:]
        if rest.startswith("/"):
            rest = rest[1:]
        return f"{drive.upper()}:/{rest}"
    return text


def find_hf_snapshot(
    model_id: str = DEFAULT_MODEL_ID,
    cache_dir: str | Path | None = None,
) -> Path | None:
    """Find the newest local HuggingFace snapshot for ``model_id``."""
    cache = (
        Path(cache_dir)
        if cache_dir is not None
        else Path.home() / ".cache" / "huggingface" / "hub"
    )
    folder = "models--" + str(model_id).replace("/", "--")
    snapshots = cache / folder / "snapshots"
    if not snapshots.exists():
        return None
    candidates = sorted(
        (
            path
            for path in snapshots.iterdir()
            if (path / "config.json").exists()
        ),
        key=lambda path: path.name,
    )
    return candidates[-1] if candidates else None


def check_wsl(
    distro: str = "Ubuntu",
    timeout: float = 120.0,
) -> dict:
    """Check that WSL, Python, uv, and the GPU are visible."""
    try:
        proc = run_wsl(
            "python3 --version && uv --version && nvidia-smi -L",
            distro=distro,
            timeout=timeout,
        )
    except Exception as exc:  # noqa: BLE001 - reported honestly
        return {
            "available": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    return {
        "available": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout": (proc.stdout or "").strip(),
        "stderr": (proc.stderr or "").strip()[-500:],
        "error": None if proc.returncode == 0 else "wsl check failed",
    }


def ensure_vllm_venv(
    venv: str = "~/vllm-venv",
    distro: str = "Ubuntu",
    install_timeout_s: float = 900.0,
) -> dict:
    """Ensure a WSL venv with vLLM installed, time-boxed by uv."""
    check_cmd = (
        f"test -x {venv}/bin/python && {venv}/bin/python -c "
        "'import vllm; print(vllm.__version__)'"
    )
    try:
        probe = run_wsl(check_cmd, distro=distro, timeout=240.0)
    except Exception as exc:  # noqa: BLE001
        probe = None
        probe_error = f"{type(exc).__name__}: {exc}"
    else:
        probe_error = None
    if probe is not None and probe.returncode == 0:
        version = (probe.stdout or "").strip().splitlines()
        return {
            "installed": True,
            "already_installed": True,
            "version": version[-1] if version else None,
            "install_s": 0.0,
            "error": None,
        }
    start = time.perf_counter()
    timeout_s = max(1, int(install_timeout_s))
    install_cmd = (
        f"set -o pipefail; mkdir -p ~/phase9; "
        f"if [ ! -x {venv}/bin/python ]; then "
        f"uv venv {venv} --python 3.12; fi; "
        f"timeout {timeout_s} uv pip install --python "
        f"{venv}/bin/python vllm 2>&1 | tee ~/phase9/vllm_install.log "
        f"| tail -20"
    )
    try:
        proc = run_wsl(
            install_cmd,
            distro=distro,
            timeout=float(install_timeout_s) + 60.0,
        )
    except subprocess.TimeoutExpired:
        return {
            "installed": False,
            "already_installed": False,
            "version": None,
            "install_s": round(time.perf_counter() - start, 3),
            "error": (
                f"vLLM install timed out after "
                f"{install_timeout_s:.0f}s"
            ),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "installed": False,
            "already_installed": False,
            "version": None,
            "install_s": round(time.perf_counter() - start, 3),
            "error": f"{type(exc).__name__}: {exc}",
        }
    install_s = time.perf_counter() - start
    log_tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    log_tail = log_tail[-2000:]
    if proc.returncode != 0:
        return {
            "installed": False,
            "already_installed": False,
            "version": None,
            "install_s": round(install_s, 3),
            "error": (
                f"uv pip install vllm exited {proc.returncode}: "
                f"{log_tail[-500:]}"
            ),
            "log_tail": log_tail,
        }
    try:
        verify = run_wsl(check_cmd, distro=distro, timeout=240.0)
    except Exception as exc:  # noqa: BLE001
        return {
            "installed": False,
            "already_installed": False,
            "version": None,
            "install_s": round(install_s, 3),
            "error": f"verify failed: {type(exc).__name__}: {exc}",
            "log_tail": log_tail,
        }
    if verify.returncode != 0:
        return {
            "installed": False,
            "already_installed": False,
            "version": None,
            "install_s": round(install_s, 3),
            "error": (
                f"vLLM import failed after install: "
                f"{(verify.stderr or verify.stdout or '').strip()[-500:]}"
            ),
            "log_tail": log_tail,
        }
    version = (verify.stdout or "").strip().splitlines()
    return {
        "installed": True,
        "already_installed": False,
        "version": version[-1] if version else None,
        "install_s": round(install_s, 3),
        "error": None,
        "log_tail": log_tail,
    }


def prepare_wsl_model(
    model_id: str = DEFAULT_MODEL_ID,
    wsl_model_dir: str = "~/models/Qwen2.5-0.5B-Instruct",
    distro: str = "Ubuntu",
    timeout: float = 300.0,
    hf_cache_dir: str | Path | None = None,
) -> dict:
    """Ensure the model directory exists inside WSL (download or copy)."""
    check_cmd = f"test -f {wsl_model_dir}/config.json"
    try:
        existing = run_wsl(check_cmd, distro=distro, timeout=120.0)
    except Exception as exc:  # noqa: BLE001
        return {
            "ready": False,
            "source": None,
            "path": wsl_model_dir,
            "error": f"{type(exc).__name__}: {exc}",
        }
    if existing.returncode == 0:
        return {
            "ready": True,
            "source": "existing",
            "path": wsl_model_dir,
            "error": None,
        }
    download_cmd = (
        f"mkdir -p {wsl_model_dir} && "
        f"~/vllm-venv/bin/hf download {model_id} "
        f"--local-dir {wsl_model_dir}"
    )
    try:
        downloaded = run_wsl(
            download_cmd, distro=distro, timeout=float(timeout)
        )
    except Exception as exc:  # noqa: BLE001
        downloaded = None
        download_error = f"{type(exc).__name__}: {exc}"
    else:
        download_error = None
    if downloaded is not None and downloaded.returncode == 0:
        verify = run_wsl(check_cmd, distro=distro, timeout=120.0)
        if verify.returncode == 0:
            return {
                "ready": True,
                "source": "hf_download",
                "path": wsl_model_dir,
                "error": None,
            }
    snapshot = find_hf_snapshot(model_id, cache_dir=hf_cache_dir)
    copy_error = None
    if snapshot is not None:
        wsl_source = windows_to_wsl_path(snapshot)
        copy_cmd = (
            f"mkdir -p {wsl_model_dir} && "
            f"cp -rL {wsl_source}/. {wsl_model_dir}/"
        )
        try:
            copied = run_wsl(
                copy_cmd, distro=distro, timeout=float(timeout) * 2.0
            )
        except Exception as exc:  # noqa: BLE001
            copy_error = f"{type(exc).__name__}: {exc}"
        else:
            copy_error = None
            if copied.returncode == 0:
                verify = run_wsl(check_cmd, distro=distro, timeout=120.0)
                if verify.returncode == 0:
                    return {
                        "ready": True,
                        "source": "copied_from_windows_cache",
                        "path": wsl_model_dir,
                        "error": None,
                    }
    error = download_error or copy_error or "model download/copy failed"
    if downloaded is not None and downloaded.returncode != 0:
        error = (
            f"hf download exited {downloaded.returncode}: "
            f"{((downloaded.stderr or downloaded.stdout or '').strip())[-300:]}"
        )
    return {
        "ready": False,
        "source": None,
        "path": wsl_model_dir,
        "error": error,
    }


VLLM_WORKER_SCRIPT = r'''"""Offline vLLM benchmark worker (run inside WSL)."""

import argparse
import asyncio
import json
import time
from pathlib import Path


def _stats(values):
    if not values:
        return {
            "p50": None,
            "p95": None,
            "mean": None,
            "min": None,
            "max": None,
        }
    ordered = sorted(values)

    def q(p):
        if len(ordered) == 1:
            return float(ordered[0])
        pos = p * (len(ordered) - 1)
        lo = int(pos)
        hi = min(lo + 1, len(ordered) - 1)
        frac = pos - lo
        return float(ordered[lo] + frac * (ordered[hi] - ordered[lo]))

    return {
        "p50": round(q(0.50), 3),
        "p95": round(q(0.95), 3),
        "mean": round(sum(ordered) / len(ordered), 3),
        "min": round(float(ordered[0]), 3),
        "max": round(float(ordered[-1]), 3),
    }


def _summarize(timings, wall_s):
    total_tokens = sum(int(t.get("output_tokens", 0)) for t in timings)
    ttfts = [
        float(t["ttft_ms"])
        for t in timings
        if t.get("ttft_ms") is not None
    ]
    latencies = [float(t["latency_ms"]) for t in timings]
    return {
        "requests": len(timings),
        "total_output_tokens": total_tokens,
        "wall_s": round(wall_s, 4),
        "throughput_tok_s": (
            round(total_tokens / wall_s, 3) if wall_s > 0 else 0.0
        ),
        "ttft_ms": _stats(ttfts),
        "latency_ms": _stats(latencies),
        "per_request": timings,
    }


def _render(tokenizer, prompt):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )


async def _run_async(args, prompts, result):
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    rendered = [_render(tokenizer, prompt) for prompt in prompts]
    engine_args = AsyncEngineArgs(
        model=args.model,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        dtype="float16",
        enforce_eager=bool(args.enforce_eager),
        disable_log_stats=True,
        seed=args.seed,
    )
    init_start = time.perf_counter()
    engine = AsyncLLMEngine.from_engine_args(engine_args)
    result["engine_init_s"] = round(time.perf_counter() - init_start, 3)
    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_new_tokens,
        seed=args.seed,
    )

    async def run_one(prompt, request_id):
        start = time.perf_counter()
        first = None
        last = None
        async for output in engine.generate(prompt, sampling, request_id):
            if first is None:
                first = time.perf_counter() - start
            last = output
        end = time.perf_counter() - start
        token_ids = list(last.outputs[0].token_ids)
        return {
            "ttft_ms": (
                round(first * 1000.0, 3) if first is not None else None
            ),
            "latency_ms": round(end * 1000.0, 3),
            "output_tokens": len(token_ids),
            "text": last.outputs[0].text,
        }

    for i in range(args.warmup):
        await run_one(rendered[i % len(rendered)], f"warmup-{i}")

    seq_timings = []
    seq_start = time.perf_counter()
    for i, prompt in enumerate(rendered):
        timing = await run_one(prompt, f"seq-{i}")
        timing["prompt_index"] = i
        seq_timings.append(timing)
    seq_wall = time.perf_counter() - seq_start
    result["sequential"] = _summarize(seq_timings, seq_wall)

    batch_start = time.perf_counter()
    batch_results = await asyncio.gather(
        *[
            run_one(prompt, f"batch-{i}")
            for i, prompt in enumerate(rendered)
        ]
    )
    batch_wall = time.perf_counter() - batch_start
    batch_timings = []
    for i, timing in enumerate(batch_results):
        timing["prompt_index"] = i
        batch_timings.append(timing)
    result["batched"] = _summarize(batch_timings, batch_wall)
    result["throughput_tok_s"] = result["batched"]["throughput_tok_s"]
    result["ttft_ms"] = result["sequential"]["ttft_ms"]
    result["latency_ms"] = result["sequential"]["latency_ms"]
    try:
        shutdown = getattr(engine, "shutdown", None)
        if shutdown is not None:
            maybe = shutdown()
            if asyncio.iscoroutine(maybe):
                await maybe
    except Exception:
        pass


def _run_sync(args, prompts, result):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    rendered = [_render(tokenizer, prompt) for prompt in prompts]
    init_start = time.perf_counter()
    llm = LLM(
        model=args.model,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        dtype="float16",
        enforce_eager=bool(args.enforce_eager),
        seed=args.seed,
    )
    result["engine_init_s"] = round(time.perf_counter() - init_start, 3)
    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_new_tokens,
        seed=args.seed,
    )
    for i in range(args.warmup):
        llm.generate([rendered[i % len(rendered)]], sampling)
    seq_timings = []
    seq_start = time.perf_counter()
    for i, prompt in enumerate(rendered):
        start = time.perf_counter()
        outputs = llm.generate([prompt], sampling)
        latency = time.perf_counter() - start
        token_ids = list(outputs[0].outputs[0].token_ids)
        seq_timings.append(
            {
                "prompt_index": i,
                "ttft_ms": None,
                "latency_ms": round(latency * 1000.0, 3),
                "output_tokens": len(token_ids),
                "text": outputs[0].outputs[0].text,
            }
        )
    seq_wall = time.perf_counter() - seq_start
    result["sequential"] = _summarize(seq_timings, seq_wall)
    batch_start = time.perf_counter()
    outputs = llm.generate(rendered, sampling)
    batch_wall = time.perf_counter() - batch_start
    batch_timings = []
    for i, output in enumerate(outputs):
        token_ids = list(output.outputs[0].token_ids)
        batch_timings.append(
            {
                "prompt_index": i,
                "ttft_ms": None,
                "latency_ms": round(batch_wall * 1000.0, 3),
                "output_tokens": len(token_ids),
                "text": output.outputs[0].text,
            }
        )
    result["batched"] = _summarize(batch_timings, batch_wall)
    result["throughput_tok_s"] = result["batched"]["throughput_tok_s"]
    result["ttft_ms"] = result["sequential"]["ttft_ms"]
    result["latency_ms"] = result["sequential"]["latency_ms"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts-json", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    parser.add_argument("--max-model-len", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument(
        "--engine", choices=["async", "sync"], default="async"
    )
    args = parser.parse_args()
    prompts = json.loads(
        Path(args.prompts_json).read_text(encoding="utf-8")
    )
    result = {"ran": False, "blocker": None}
    try:
        import torch
        import vllm

        result["vllm_version"] = getattr(vllm, "__version__", "unknown")
        result["torch_version"] = torch.__version__
        result["cuda_available"] = bool(torch.cuda.is_available())
        result["device_name"] = (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        )
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available inside WSL")
        result["config"] = {
            "model": args.model,
            "num_prompts": len(prompts),
            "max_new_tokens": args.max_new_tokens,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "max_model_len": args.max_model_len,
            "seed": args.seed,
            "warmup": args.warmup,
            "enforce_eager": bool(args.enforce_eager),
            "engine": args.engine,
        }
        if args.engine == "async":
            try:
                asyncio.run(_run_async(args, prompts, result))
            except ImportError:
                _run_sync(args, prompts, result)
        else:
            _run_sync(args, prompts, result)
        result["ran"] = True
    except Exception as exc:  # noqa: BLE001 - reported honestly
        result["ran"] = False
        result["blocker"] = f"{type(exc).__name__}: {exc}"
    Path(args.out).write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
'''


def _gpu_memory_mb(distro: str = "Ubuntu") -> dict:
    try:
        proc = run_wsl(
            "nvidia-smi --query-gpu=memory.free,memory.total "
            "--format=csv,noheader,nounits",
            distro=distro,
            timeout=120.0,
        )
    except Exception as exc:  # noqa: BLE001
        return {"free_mb": None, "total_mb": None, "error": str(exc)}
    if proc.returncode != 0:
        return {
            "free_mb": None,
            "total_mb": None,
            "error": (proc.stderr or proc.stdout or "").strip()[-200:],
        }
    try:
        first = (proc.stdout or "").strip().splitlines()[0]
        free_text, total_text = [part.strip() for part in first.split(",")]
        return {
            "free_mb": int(float(free_text)),
            "total_mb": int(float(total_text)),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "free_mb": None,
            "total_mb": None,
            "error": f"parse failed: {exc}",
        }


def _choose_utilization(
    requested: float,
    free_mb: int | None,
    total_mb: int | None,
) -> float:
    requested = max(0.05, min(0.95, float(requested)))
    if free_mb is None or total_mb is None or total_mb <= 0:
        return round(requested, 2)
    safe = max(0.2, (float(free_mb) - 350.0) / float(total_mb))
    return round(max(0.2, min(requested, safe)), 2)


def run_vllm_in_wsl(
    model_id: str = DEFAULT_MODEL_ID,
    prompts: tuple[str, ...] | list[str] = DEFAULT_PROMPTS,
    max_new_tokens: int = 48,
    seed: int = 1337,
    distro: str = "Ubuntu",
    venv: str = "~/vllm-venv",
    model_dir: str = "~/models/Qwen2.5-0.5B-Instruct",
    gpu_memory_utilization: float = 0.6,
    max_model_len: int = 256,
    install_timeout_s: float = 900.0,
    worker_timeout_s: float = 600.0,
    enforce_eager: bool = True,
    warmup: int = 1,
    hf_cache_dir: str | Path | None = None,
    worker_runner=None,
) -> dict:
    """Install (if needed), prepare the model, and run the vLLM worker."""
    prompts = list(prompts)
    result: dict = {
        "ran": False,
        "blocker": None,
        "attempts": [],
    }
    wsl_info = check_wsl(distro=distro)
    result["wsl"] = wsl_info
    if not wsl_info.get("available"):
        result["blocker"] = (
            "WSL unavailable: "
            f"{wsl_info.get('error') or wsl_info.get('stderr')}"
        )
        return result
    venv_info = ensure_vllm_venv(
        venv=venv, distro=distro, install_timeout_s=install_timeout_s
    )
    result["install"] = venv_info
    if not venv_info.get("installed"):
        result["blocker"] = (
            f"vLLM install failed: {venv_info.get('error')}"
        )
        return result
    model_info = prepare_wsl_model(
        model_id=model_id,
        wsl_model_dir=model_dir,
        distro=distro,
        hf_cache_dir=hf_cache_dir,
    )
    result["model"] = model_info
    if not model_info.get("ready"):
        result["blocker"] = (
            f"model preparation failed: {model_info.get('error')}"
        )
        return result
    memory = _gpu_memory_mb(distro=distro)
    result["gpu_memory"] = memory
    utilization = _choose_utilization(
        gpu_memory_utilization,
        memory.get("free_mb"),
        memory.get("total_mb"),
    )
    result["gpu_memory_utilization_requested"] = float(
        gpu_memory_utilization
    )
    result["gpu_memory_utilization_used"] = utilization
    attempts = [utilization]
    if utilization > 0.25:
        attempts.append(round(max(0.2, utilization - 0.1), 2))
    if utilization > 0.35:
        attempts.append(round(max(0.2, utilization - 0.2), 2))
    runner = worker_runner if worker_runner is not None else run_wsl
    with tempfile.TemporaryDirectory(prefix="tiny_llm_vllm_") as tmp:
        tmp_dir = Path(tmp)
        worker_path = tmp_dir / "vllm_worker.py"
        prompts_path = tmp_dir / "prompts.json"
        out_path = tmp_dir / "out.json"
        worker_path.write_text(VLLM_WORKER_SCRIPT, encoding="utf-8")
        prompts_path.write_text(
            json.dumps(prompts), encoding="utf-8"
        )
        wsl_tmp = windows_to_wsl_path(tmp_dir)
        wsl_worker = f"{wsl_tmp}/vllm_worker.py"
        wsl_prompts = f"{wsl_tmp}/prompts.json"
        wsl_out = f"{wsl_tmp}/out.json"
        for attempt_index, attempt_util in enumerate(attempts):
            if out_path.exists():
                out_path.unlink()
            command = (
                f"cd {wsl_tmp} && {venv}/bin/python {wsl_worker} "
                f"--model {model_dir} --prompts-json {wsl_prompts} "
                f"--out {wsl_out} --max-new-tokens {int(max_new_tokens)} "
                f"--gpu-memory-utilization {attempt_util} "
                f"--max-model-len {int(max_model_len)} "
                f"--seed {int(seed)} --warmup {int(warmup)}"
                + (" --enforce-eager" if enforce_eager else "")
            )
            attempt = {
                "attempt": attempt_index + 1,
                "gpu_memory_utilization": attempt_util,
            }
            try:
                proc = runner(
                    command,
                    distro=distro,
                    timeout=float(worker_timeout_s) + 30.0,
                )
            except subprocess.TimeoutExpired:
                attempt["error"] = (
                    f"worker timed out after {worker_timeout_s:.0f}s"
                )
                result["attempts"].append(attempt)
                result["blocker"] = attempt["error"]
                break
            except Exception as exc:  # noqa: BLE001
                attempt["error"] = f"{type(exc).__name__}: {exc}"
                result["attempts"].append(attempt)
                result["blocker"] = attempt["error"]
                break
            attempt["returncode"] = proc.returncode
            worker_result = None
            if out_path.exists():
                try:
                    worker_result = json.loads(
                        out_path.read_text(encoding="utf-8")
                    )
                except json.JSONDecodeError as exc:
                    attempt["error"] = f"invalid worker JSON: {exc}"
            if worker_result is not None:
                attempt["ran"] = bool(worker_result.get("ran"))
                attempt["blocker"] = worker_result.get("blocker")
                attempt["engine_init_s"] = worker_result.get(
                    "engine_init_s"
                )
            else:
                attempt["error"] = (
                    attempt.get("error")
                    or f"worker exited {proc.returncode} without output: "
                    f"{((proc.stderr or proc.stdout or '').strip())[-300:]}"
                )
            result["attempts"].append(attempt)
            if worker_result is not None and worker_result.get("ran"):
                result["ran"] = True
                result["blocker"] = None
                result["gpu_memory_utilization_used"] = attempt_util
                result["worker"] = worker_result
                result["vllm_version"] = worker_result.get(
                    "vllm_version"
                )
                result["torch_version"] = worker_result.get(
                    "torch_version"
                )
                result["device_name"] = worker_result.get("device_name")
                result["engine_init_s"] = worker_result.get(
                    "engine_init_s"
                )
                result["config"] = worker_result.get("config")
                result["sequential"] = worker_result.get("sequential")
                result["batched"] = worker_result.get("batched")
                result["throughput_tok_s"] = worker_result.get(
                    "throughput_tok_s"
                )
                result["ttft_ms"] = worker_result.get("ttft_ms")
                result["latency_ms"] = worker_result.get("latency_ms")
                return result
            blocker_text = str(
                attempt.get("blocker") or attempt.get("error") or ""
            ).lower()
            memory_failure = any(
                token in blocker_text
                for token in (
                    "out of memory",
                    "oom",
                    "no available memory",
                    "memory",
                )
            )
            if not memory_failure:
                result["blocker"] = (
                    attempt.get("blocker")
                    or attempt.get("error")
                    or "vLLM worker failed"
                )
                break
            result["blocker"] = (
                attempt.get("blocker")
                or attempt.get("error")
                or "vLLM worker failed"
            )
    if result["blocker"] is None:
        result["blocker"] = "vLLM worker failed"
    return result


def run_vllm_compare(
    results_path: str = "reports/phase9_vllm_results.json",
    model_id: str = DEFAULT_MODEL_ID,
    prompts: tuple[str, ...] | list[str] = DEFAULT_PROMPTS,
    max_new_tokens: int = 48,
    seed: int = 1337,
    device: str = "auto",
    run_vllm: bool = True,
    wsl_distro: str = "Ubuntu",
    gpu_memory_utilization: float = 0.6,
    install_timeout_s: float = 900.0,
    worker_timeout_s: float = 600.0,
    transformers_runner=None,
    vllm_runner=None,
) -> dict:
    """Run the transformers baseline and the WSL vLLM benchmark."""
    prompts = list(prompts)
    if not prompts:
        raise ValueError("prompts must not be empty")
    max_new_tokens = int(max_new_tokens)
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")
    if transformers_runner is not None:
        hf_result = transformers_runner()
    else:
        try:
            hf_result = benchmark_transformers(
                model_id=model_id,
                prompts=prompts,
                max_new_tokens=max_new_tokens,
                seed=seed,
                device=device,
            )
        except Exception as exc:  # noqa: BLE001
            hf_result = {
                "ran": False,
                "blocker": f"{type(exc).__name__}: {exc}",
            }
    if vllm_runner is not None:
        vllm_result = vllm_runner()
    elif run_vllm:
        try:
            vllm_result = run_vllm_in_wsl(
                model_id=model_id,
                prompts=prompts,
                max_new_tokens=max_new_tokens,
                seed=seed,
                distro=wsl_distro,
                gpu_memory_utilization=gpu_memory_utilization,
                install_timeout_s=install_timeout_s,
                worker_timeout_s=worker_timeout_s,
            )
        except Exception as exc:  # noqa: BLE001
            vllm_result = {
                "ran": False,
                "blocker": f"{type(exc).__name__}: {exc}",
            }
    else:
        vllm_result = {
            "ran": False,
            "blocker": "vLLM run disabled (--no-vllm)",
        }
    hf_ran = bool(hf_result.get("ran"))
    vllm_ran = bool(vllm_result.get("ran"))
    comparison = {
        "transformers_ran": hf_ran,
        "vllm_ran": vllm_ran,
        "throughput_speedup": None,
        "ttft_p50_speedup": None,
        "latency_p50_speedup": None,
    }
    if hf_ran and vllm_ran:
        hf_tps = float(hf_result.get("throughput_tok_s") or 0.0)
        vllm_tps = float(vllm_result.get("throughput_tok_s") or 0.0)
        if hf_tps > 0:
            comparison["throughput_speedup"] = round(
                vllm_tps / hf_tps, 3
            )
        hf_ttft = (hf_result.get("ttft_ms") or {}).get("p50")
        vllm_ttft = (vllm_result.get("ttft_ms") or {}).get("p50")
        if hf_ttft and vllm_ttft:
            comparison["ttft_p50_speedup"] = round(
                float(hf_ttft) / float(vllm_ttft), 3
            )
        hf_lat = (hf_result.get("latency_ms") or {}).get("p50")
        vllm_lat = (vllm_result.get("latency_ms") or {}).get("p50")
        if hf_lat and vllm_lat:
            comparison["latency_p50_speedup"] = round(
                float(hf_lat) / float(vllm_lat), 3
            )
    summary = {
        "vllm_ran": vllm_ran,
        "transformers_ran": hf_ran,
        "transformers_throughput_tok_s": (
            hf_result.get("throughput_tok_s") if hf_ran else None
        ),
        "vllm_throughput_tok_s": (
            vllm_result.get("throughput_tok_s") if vllm_ran else None
        ),
        "throughput_speedup": comparison["throughput_speedup"],
        "transformers_ttft_ms_p50": (
            (hf_result.get("ttft_ms") or {}).get("p50")
            if hf_ran
            else None
        ),
        "vllm_ttft_ms_p50": (
            (vllm_result.get("ttft_ms") or {}).get("p50")
            if vllm_ran
            else None
        ),
        "transformers_latency_ms_p50": (
            (hf_result.get("latency_ms") or {}).get("p50")
            if hf_ran
            else None
        ),
        "vllm_latency_ms_p50": (
            (vllm_result.get("latency_ms") or {}).get("p50")
            if vllm_ran
            else None
        ),
        "vllm_blocker": (
            None if vllm_ran else vllm_result.get("blocker")
        ),
    }
    if vllm_ran and hf_ran:
        hf_tps = summary["transformers_throughput_tok_s"] or 0.0
        vllm_tps = summary["vllm_throughput_tok_s"] or 0.0
        speedup = comparison["throughput_speedup"]
        verdict = (
            f"vLLM {vllm_tps:.1f} tok/s vs transformers "
            f"{hf_tps:.1f} tok/s"
            + (f" ({speedup:.2f}x)" if speedup is not None else "")
            + f"; TTFT p50 {summary['vllm_ttft_ms_p50']} vs "
            f"{summary['transformers_ttft_ms_p50']} ms."
        )
    elif hf_ran:
        verdict = (
            f"vLLM not run ({summary['vllm_blocker']}); transformers "
            f"baseline {summary['transformers_throughput_tok_s']:.1f} "
            f"tok/s, TTFT p50 {summary['transformers_ttft_ms_p50']} ms."
        )
    elif vllm_ran:
        verdict = (
            f"transformers failed ({hf_result.get('blocker')}); vLLM "
            f"{summary['vllm_throughput_tok_s']:.1f} tok/s."
        )
    else:
        verdict = (
            f"blocked: transformers failed ({hf_result.get('blocker')}); "
            f"vLLM not run ({summary['vllm_blocker']})."
        )
    payload = {
        "verdict": verdict,
        "summary": summary,
        "vllm_ran": vllm_ran,
        "vllm_blocker": summary["vllm_blocker"],
        "config": {
            "model_id": model_id,
            "num_prompts": len(prompts),
            "max_new_tokens": max_new_tokens,
            "seed": int(seed),
            "device": device,
            "run_vllm": bool(run_vllm),
            "wsl_distro": wsl_distro,
            "gpu_memory_utilization": float(gpu_memory_utilization),
            "install_timeout_s": float(install_timeout_s),
            "worker_timeout_s": float(worker_timeout_s),
            "prompts": prompts,
        },
        "transformers": hf_result,
        "vllm": vllm_result,
        "comparison": comparison,
        "caveats": [
            "The transformers baseline runs on Windows; vLLM runs inside "
            "WSL Ubuntu on the same laptop GPU, so host overhead and GPU "
            "sharing affect both sides.",
            "vLLM runs with enforce_eager=True and max_model_len=256 to "
            "keep startup time and GPU memory small on a 4 GB shared GPU.",
            "Throughput is total output tokens divided by wall time; TTFT "
            "and latency percentiles come from sequential requests.",
            "Both backends use pure greedy decoding (temperature 0, "
            "repetition_penalty 1.0) so the comparison is like-for-like; "
            "Qwen's generation_config defaults to repetition_penalty 1.1.",
            "vLLM batched throughput runs all prompts concurrently; "
            "transformers batched throughput uses one padded batch.",
        ],
    }
    if results_path:
        path = Path(results_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark vLLM (WSL) vs HuggingFace transformers on "
            "Qwen/Qwen2.5-0.5B-Instruct."
        )
    )
    parser.add_argument(
        "--results",
        default="reports/phase9_vllm_results.json",
        help=(
            "path for the results JSON "
            "(default: reports/phase9_vllm_results.json)"
        ),
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
        help=f"model id (default: {DEFAULT_MODEL_ID})",
    )
    parser.add_argument(
        "--num-prompts",
        type=int,
        default=len(DEFAULT_PROMPTS),
        help=f"number of prompts (default: {len(DEFAULT_PROMPTS)})",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=48,
        help="max new tokens per request (default: 48)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="random seed (default: 1337)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="transformers device (default: auto)",
    )
    parser.add_argument(
        "--no-vllm",
        action="store_true",
        help="skip the WSL vLLM run",
    )
    parser.add_argument(
        "--wsl-distro",
        default="Ubuntu",
        help="WSL distribution (default: Ubuntu)",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.6,
        help="vLLM GPU memory fraction (default: 0.6)",
    )
    parser.add_argument(
        "--install-timeout",
        type=float,
        default=900.0,
        help="vLLM install time-box in seconds (default: 900)",
    )
    parser.add_argument(
        "--worker-timeout",
        type=float,
        default=600.0,
        help="vLLM worker time-box in seconds (default: 600)",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    prompts = list(DEFAULT_PROMPTS[: max(1, int(args.num_prompts))])
    try:
        results = run_vllm_compare(
            results_path=args.results,
            model_id=args.model_id,
            prompts=prompts,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
            device=args.device,
            run_vllm=not args.no_vllm,
            wsl_distro=args.wsl_distro,
            gpu_memory_utilization=args.gpu_memory_utilization,
            install_timeout_s=args.install_timeout,
            worker_timeout_s=args.worker_timeout,
        )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from None
    summary = results["summary"]
    print(f"Wrote vLLM comparison results: {args.results}")
    print(
        f"vllm_ran={summary['vllm_ran']} "
        f"transformers_ran={summary['transformers_ran']} "
        f"transformers_tok_s={summary['transformers_throughput_tok_s']} "
        f"vllm_tok_s={summary['vllm_throughput_tok_s']} "
        f"throughput_speedup={summary['throughput_speedup']} "
        f"transformers_ttft_p50_ms="
        f"{summary['transformers_ttft_ms_p50']} "
        f"vllm_ttft_p50_ms={summary['vllm_ttft_ms_p50']}"
    )
    if summary["vllm_blocker"]:
        print(f"vllm_blocker={summary['vllm_blocker']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
