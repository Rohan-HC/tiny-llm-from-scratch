"""Multi-LoRA serving: one base model, many adapters, per-request routing.

The Phase 3 name-extraction adapter (``checkpoints/phase3/lora/adapter.pt``)
is loaded once and three additional adapters are derived deterministically in
memory by rescaling or perturbing its ``B`` matrices, so no extra checkpoint
files are written.  :class:`MultiLoRAServer` wraps a single LoRA-enabled base
model and copies the requested adapter's ``A``/``B`` tensors into the shared
:class:`~tiny_llm.lora.LoRALinear` modules before decoding, skipping the copy
when that adapter is already active.

The benchmark compares per-request adapter switching (interleaved requests)
against grouped serving and single-adapter serving (one dedicated model per
adapter, plus one shared model with a single adapter), verifies that outputs
match single-adapter runs exactly, and reports adapter accuracy on the name
task.
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .finetune import evaluate_task
from .generate import load_model
from .kv_cache import generate_cached
from .lora import LoRALinear, apply_lora, lora_state_dict
from .tasks import build_name_task
from .tokenizer import BPETokenizer
from .utils import resolve_device, set_seed

__all__ = [
    "AdapterSpec",
    "ServeRequest",
    "ServeResult",
    "MultiLoRAServer",
    "SingleAdapterServer",
    "load_adapter_payload",
    "build_adapter_variants",
    "run_multi_lora_benchmark",
    "build_parser",
    "main",
]


@dataclass
class AdapterSpec:
    """A named LoRA adapter held in memory."""

    name: str
    state: dict[str, torch.Tensor]
    config: dict = field(default_factory=dict)
    description: str = ""
    derived_from: str | None = None
    scale: float = 1.0

    def num_params(self) -> int:
        return int(sum(tensor.numel() for tensor in self.state.values()))

    def memory_bytes(self) -> int:
        return int(
            sum(
                tensor.numel() * tensor.element_size()
                for tensor in self.state.values()
            )
        )


@dataclass
class ServeRequest:
    """One generation request routed to a named adapter."""

    prompt_ids: list[int]
    adapter: str
    max_new_tokens: int = 8
    temperature: float = 0.0
    top_k: int | None = None
    top_p: float | None = None
    prompt_index: int | None = None


@dataclass
class ServeResult:
    """Result of serving one request."""

    adapter: str
    output_ids: list[int]
    text: str | None
    switch_s: float
    generate_s: float
    total_s: float
    switched: bool
    prompt_index: int | None = None


def load_adapter_payload(path) -> dict:
    """Load an adapter file saved by :func:`tiny_llm.lora.save_lora`."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"adapter not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(payload, dict)
        or "lora" not in payload
        or "config" not in payload
    ):
        raise ValueError(f"{path} must contain 'lora' and 'config' entries")
    if not isinstance(payload["lora"], dict):
        raise ValueError("'lora' entry must be a state dict")
    return payload


def build_adapter_variants(
    base_payload: dict, seed: int = 1337
) -> dict[str, AdapterSpec]:
    """Create the original adapter plus scaled and perturbed variants."""
    base_state = {
        key: tensor.detach().cpu().clone()
        for key, tensor in base_payload["lora"].items()
    }
    base_config = dict(base_payload["config"])
    variants: dict[str, AdapterSpec] = {}

    variants["name_v1"] = AdapterSpec(
        name="name_v1",
        state={key: tensor.clone() for key, tensor in base_state.items()},
        config={**base_config, "scale": 1.0},
        description="Phase 3 name-extraction adapter (original)",
        derived_from=None,
        scale=1.0,
    )

    for name, scale, description in (
        ("name_half", 0.5, "name_v1 with B scaled by 0.5 (effective alpha 8)"),
        ("name_strong", 1.5, "name_v1 with B scaled by 1.5 (effective alpha 24)"),
    ):
        state = {}
        for key, tensor in base_state.items():
            if key.endswith(".B"):
                state[key] = (tensor.to(torch.float32) * scale).to(tensor.dtype)
            else:
                state[key] = tensor.clone()
        variants[name] = AdapterSpec(
            name=name,
            state=state,
            config={**base_config, "scale": float(scale), "derived_from": "name_v1"},
            description=description,
            derived_from="name_v1",
            scale=float(scale),
        )

    generator = torch.Generator().manual_seed(seed)
    perturb_std = 0.02
    perturbed_state = {}
    for key, tensor in base_state.items():
        if key.endswith(".B"):
            noise = (
                torch.randn(tensor.shape, generator=generator, dtype=torch.float32)
                * perturb_std
            )
            perturbed_state[key] = (tensor.to(torch.float32) + noise).to(tensor.dtype)
        else:
            perturbed_state[key] = tensor.clone()
    variants["name_perturbed"] = AdapterSpec(
        name="name_perturbed",
        state=perturbed_state,
        config={
            **base_config,
            "scale": 1.0,
            "perturb_std": perturb_std,
            "derived_from": "name_v1",
        },
        description=(
            f"name_v1 with deterministic Gaussian noise (std {perturb_std}) "
            "added to B"
        ),
        derived_from="name_v1",
        scale=1.0,
    )
    return variants


def _adapter_pairs(
    model: torch.nn.Module,
    state: dict[str, torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    expected = lora_state_dict(model)
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing keys: {', '.join(missing)}")
        if unexpected:
            details.append(f"unexpected keys: {', '.join(unexpected)}")
        raise ValueError("LoRA state dict mismatch: " + "; ".join(details))
    pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for key, target in expected.items():
        tensor = state[key].detach().to(device=device, dtype=dtype)
        if tuple(tensor.shape) != tuple(target.shape):
            raise ValueError(
                f"shape mismatch for {key}: expected {tuple(target.shape)}, "
                f"got {tuple(tensor.shape)}"
            )
        pairs.append((target, tensor))
    return pairs


class MultiLoRAServer:
    """Serve multiple named LoRA adapters from one shared base model."""

    def __init__(
        self,
        model: torch.nn.Module,
        adapters: dict[str, AdapterSpec],
        tokenizer=None,
        device: str | torch.device | None = None,
    ) -> None:
        if not adapters:
            raise ValueError("at least one adapter is required")
        self.model = model
        self.tokenizer = tokenizer
        self.adapters = dict(adapters)
        try:
            param = next(model.parameters())
            default_device = param.device
            default_dtype = param.dtype
        except StopIteration:
            default_device = torch.device("cpu")
            default_dtype = torch.float32
        self.device = (
            torch.device(device) if device is not None else default_device
        )
        self.dtype = default_dtype
        self._pairs: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        for name, spec in self.adapters.items():
            self._pairs[name] = _adapter_pairs(
                model, spec.state, self.device, self.dtype
            )
        self.active_adapter: str | None = None
        self.switch_count = 0
        self.cache_hits = 0
        self.request_count = 0
        self.switch_time_total_s = 0.0
        self.model.eval()

    @property
    def adapter_names(self) -> list[str]:
        return list(self.adapters)

    def set_adapter(self, name: str, sync: bool = False) -> float:
        """Make ``name`` active; returns seconds spent copying weights."""
        if name not in self._pairs:
            raise KeyError(f"unknown adapter: {name}")
        if name == self.active_adapter:
            self.cache_hits += 1
            return 0.0
        if sync and self.device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            for target, tensor in self._pairs[name]:
                target.copy_(tensor)
        if sync and self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        self.active_adapter = name
        self.switch_count += 1
        self.switch_time_total_s += elapsed
        return elapsed

    def generate(
        self,
        prompt_ids: list[int],
        adapter: str,
        max_new_tokens: int = 8,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        prompt_index: int | None = None,
    ) -> ServeResult:
        """Switch to ``adapter`` if needed and greedily/sample decode."""
        if adapter not in self._pairs:
            raise KeyError(f"unknown adapter: {adapter}")
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        if max_new_tokens < 0:
            raise ValueError(
                f"max_new_tokens must be non-negative, got {max_new_tokens}"
            )
        if len(prompt_ids) + max_new_tokens > self.model.cfg.block_size:
            raise ValueError(
                f"prompt tokens ({len(prompt_ids)}) + max_new_tokens "
                f"({max_new_tokens}) exceeds block_size "
                f"({self.model.cfg.block_size})"
            )
        before = self.switch_count
        switch_s = self.set_adapter(adapter)
        switched = self.switch_count > before
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        start = time.perf_counter()
        with torch.no_grad():
            out = generate_cached(
                self.model,
                idx,
                max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        generate_s = time.perf_counter() - start
        output_ids = [int(tok) for tok in out[0, len(prompt_ids) :].tolist()]
        text = (
            self.tokenizer.decode(output_ids)
            if self.tokenizer is not None
            else None
        )
        self.request_count += 1
        return ServeResult(
            adapter=adapter,
            output_ids=output_ids,
            text=text,
            switch_s=float(switch_s),
            generate_s=float(generate_s),
            total_s=float(switch_s + generate_s),
            switched=bool(switched),
            prompt_index=prompt_index,
        )

    def serve(
        self, requests: list[ServeRequest], group_by_adapter: bool = False
    ) -> list[ServeResult]:
        """Serve requests in order, optionally grouped by adapter name."""
        if group_by_adapter:
            order = sorted(
                range(len(requests)),
                key=lambda i: (requests[i].adapter, i),
            )
        else:
            order = list(range(len(requests)))
        results: list[ServeResult | None] = [None] * len(requests)
        for index in order:
            request = requests[index]
            results[index] = self.generate(
                request.prompt_ids,
                request.adapter,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                prompt_index=request.prompt_index,
            )
        return [result for result in results if result is not None]

    def stats(self) -> dict:
        mean_switch_ms = (
            1000.0 * self.switch_time_total_s / self.switch_count
            if self.switch_count > 0
            else 0.0
        )
        return {
            "active_adapter": self.active_adapter,
            "switch_count": int(self.switch_count),
            "cache_hits": int(self.cache_hits),
            "request_count": int(self.request_count),
            "switch_time_total_ms": float(self.switch_time_total_s * 1000.0),
            "mean_switch_ms": float(mean_switch_ms),
        }

    def memory_bytes(self) -> dict:
        base_bytes = int(
            sum(
                param.numel() * param.element_size()
                for name, param in self.model.named_parameters()
                if not (name.endswith(".A") or name.endswith(".B"))
            )
        )
        adapter_bytes = int(
            sum(spec.memory_bytes() for spec in self.adapters.values())
        )
        return {
            "base_model_bytes": base_bytes,
            "adapter_bytes": adapter_bytes,
            "total_bytes": base_bytes + adapter_bytes,
            "num_adapters": len(self.adapters),
        }


class SingleAdapterServer:
    """One model with one adapter loaded once (no switching)."""

    def __init__(self, model: torch.nn.Module, tokenizer=None) -> None:
        self.model = model
        self.tokenizer = tokenizer
        try:
            param = next(model.parameters())
            self.device = param.device
        except StopIteration:
            self.device = torch.device("cpu")
        self.model.eval()
        self.request_count = 0

    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 8,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        prompt_index: int | None = None,
    ) -> ServeResult:
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        if max_new_tokens < 0:
            raise ValueError(
                f"max_new_tokens must be non-negative, got {max_new_tokens}"
            )
        if len(prompt_ids) + max_new_tokens > self.model.cfg.block_size:
            raise ValueError(
                f"prompt tokens ({len(prompt_ids)}) + max_new_tokens "
                f"({max_new_tokens}) exceeds block_size "
                f"({self.model.cfg.block_size})"
            )
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        start = time.perf_counter()
        with torch.no_grad():
            out = generate_cached(
                self.model,
                idx,
                max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        generate_s = time.perf_counter() - start
        output_ids = [int(tok) for tok in out[0, len(prompt_ids) :].tolist()]
        text = (
            self.tokenizer.decode(output_ids)
            if self.tokenizer is not None
            else None
        )
        self.request_count += 1
        return ServeResult(
            adapter="",
            output_ids=output_ids,
            text=text,
            switch_s=0.0,
            generate_s=float(generate_s),
            total_s=float(generate_s),
            switched=False,
            prompt_index=prompt_index,
        )

    def serve(self, requests: list[ServeRequest]) -> list[ServeResult]:
        results = []
        for request in requests:
            result = self.generate(
                request.prompt_ids,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                prompt_index=request.prompt_index,
            )
            result.adapter = request.adapter
            results.append(result)
        return results


def _make_lora_model(
    base_model: torch.nn.Module,
    spec: AdapterSpec,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.nn.Module:
    model = copy.deepcopy(base_model).to(device=device, dtype=dtype)
    config = spec.config
    r = int(config.get("r", 8))
    alpha = float(config.get("alpha", 16.0))
    dropout = float(config.get("dropout", 0.0))
    target_modules = tuple(
        config.get("target_modules", ("qkv", "proj", "fc"))
    )
    apply_lora(
        model,
        r=r,
        alpha=alpha,
        dropout=dropout,
        target_modules=target_modules,
    )
    pairs = _adapter_pairs(model, spec.state, device, dtype)
    with torch.no_grad():
        for target, tensor in pairs:
            target.copy_(tensor)
    model.eval()
    return model


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(
        len(ordered) - 1,
        max(0, int(round((pct / 100.0) * (len(ordered) - 1)))),
    )
    return float(ordered[index])


def _serve_metrics(
    results: list[ServeResult],
    total_s: float,
    stats: dict | None = None,
    repeat_times: list[float] | None = None,
) -> dict:
    latencies_ms = [result.total_s * 1000.0 for result in results]
    switch_ms = [result.switch_s * 1000.0 for result in results]
    total_tokens = sum(len(result.output_ids) for result in results)
    times = list(repeat_times) if repeat_times else [total_s]
    median_s = float(statistics.median(times))
    switch_total_ms = float(sum(switch_ms))
    metrics = {
        "n_requests": int(len(results)),
        "total_tokens": int(total_tokens),
        "total_s": float(median_s),
        "repeat_times_s": [float(value) for value in times],
        "throughput_req_s": float(len(results) / median_s)
        if median_s > 0
        else 0.0,
        "throughput_tok_s": float(total_tokens / median_s)
        if median_s > 0
        else 0.0,
        "latency_ms_p50": _percentile(latencies_ms, 50),
        "latency_ms_p95": _percentile(latencies_ms, 95),
        "mean_latency_ms": float(
            sum(latencies_ms) / len(latencies_ms)
        )
        if latencies_ms
        else 0.0,
        "switch_time_total_ms": switch_total_ms,
        "switch_overhead_fraction": float(
            switch_total_ms / (median_s * 1000.0)
        )
        if median_s > 0
        else 0.0,
        "mean_switch_ms": float(
            sum(switch_ms) / len(switch_ms)
        )
        if switch_ms
        else 0.0,
        "switches": int(sum(1 for result in results if result.switched)),
    }
    if stats is not None:
        metrics["stats"] = stats
    return metrics


def _median_throughput_ratio(
    mode_times: list[float], baseline_times: list[float]
) -> float:
    ratios = [
        baseline / mode
        for mode, baseline in zip(mode_times, baseline_times)
        if mode > 0 and baseline > 0
    ]
    return float(statistics.median(ratios)) if ratios else 0.0


def _switch_microbench(
    server: MultiLoRAServer, iters: int = 50
) -> dict:
    names = server.adapter_names
    if len(names) < 2:
        return {
            "iters": 0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "bytes_per_switch": 0,
        }
    server.active_adapter = None
    times_ms: list[float] = []
    for i in range(iters):
        name = names[i % len(names)]
        elapsed = server.set_adapter(name, sync=True)
        times_ms.append(elapsed * 1000.0)
    bytes_per_switch = sum(
        tensor.numel() * tensor.element_size()
        for _, tensor in server._pairs[names[0]]
    )
    return {
        "iters": int(iters),
        "mean_ms": float(sum(times_ms) / len(times_ms)),
        "p50_ms": _percentile(times_ms, 50),
        "p95_ms": _percentile(times_ms, 95),
        "bytes_per_switch": int(bytes_per_switch),
    }


def _build_requests(
    examples: list[dict],
    adapter_names: list[str],
    requests_per_adapter: int,
    max_new_tokens: int,
) -> list[ServeRequest]:
    if not examples:
        raise ValueError("examples must not be empty")
    if requests_per_adapter < 1:
        raise ValueError(
            f"requests_per_adapter must be >= 1, got {requests_per_adapter}"
        )
    if len(examples) < requests_per_adapter:
        raise ValueError(
            f"need at least {requests_per_adapter} examples, got {len(examples)}"
        )
    requests: list[ServeRequest] = []
    for i in range(requests_per_adapter):
        for name in adapter_names:
            requests.append(
                ServeRequest(
                    prompt_ids=list(examples[i]["prompt_ids"]),
                    adapter=name,
                    max_new_tokens=max_new_tokens,
                    prompt_index=i,
                )
            )
    return requests


def _verify_outputs(
    reference: list[ServeResult],
    candidate: list[ServeResult],
    label: str,
) -> dict:
    if len(reference) != len(candidate):
        return {
            "label": label,
            "n_requests": int(len(candidate)),
            "exact_match_count": 0,
            "exact_match_rate": 0.0,
            "all_match": False,
            "mismatches": [{"reason": "length mismatch"}],
        }
    mismatches = []
    for i, (ref, cand) in enumerate(zip(reference, candidate)):
        if list(ref.output_ids) != list(cand.output_ids):
            mismatches.append(
                {
                    "request_index": i,
                    "adapter": cand.adapter,
                    "prompt_index": cand.prompt_index,
                    "reference_ids": list(ref.output_ids),
                    "candidate_ids": list(cand.output_ids),
                }
            )
    count = len(candidate) - len(mismatches)
    return {
        "label": label,
        "n_requests": int(len(candidate)),
        "exact_match_count": int(count),
        "exact_match_rate": float(count / len(candidate))
        if candidate
        else 0.0,
        "all_match": bool(not mismatches),
        "mismatches": mismatches,
    }


def _run_switch_mode(
    shared_model: torch.nn.Module,
    adapters: dict[str, AdapterSpec],
    tokenizer,
    device: torch.device,
    requests: list[ServeRequest],
    group_by_adapter: bool,
    repeat: int,
) -> tuple[list[ServeResult], dict, list[float]]:
    first_results = None
    first_stats = None
    times: list[float] = []
    for _ in range(repeat):
        server = MultiLoRAServer(
            shared_model, adapters, tokenizer=tokenizer, device=device
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        results = server.serve(requests, group_by_adapter=group_by_adapter)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
        if first_results is None:
            first_results = results
            first_stats = server.stats()
    return first_results, first_stats, times


def _run_dedicated_mode(
    dedicated_servers: dict[str, SingleAdapterServer],
    requests: list[ServeRequest],
    device: torch.device,
    repeat: int,
) -> tuple[list[ServeResult], list[float]]:
    first_results = None
    times: list[float] = []
    for _ in range(repeat):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        results: list[ServeResult] = []
        for request in requests:
            result = dedicated_servers[request.adapter].generate(
                request.prompt_ids,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                prompt_index=request.prompt_index,
            )
            result.adapter = request.adapter
            results.append(result)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
        if first_results is None:
            first_results = results
    return first_results, times


def _run_shared_mode(
    shared_single_server: SingleAdapterServer,
    shared_requests: list[ServeRequest],
    device: torch.device,
    repeat: int,
) -> tuple[list[ServeResult], list[float]]:
    first_results = None
    times: list[float] = []
    for _ in range(repeat):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        results = shared_single_server.serve(shared_requests)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
        if first_results is None:
            first_results = results
    return first_results, times


def run_multi_lora_benchmark(
    checkpoint="checkpoints/phase2/clean/best.pt",
    tokenizer_path="data/phase2/tokenizer.json",
    adapter_path="checkpoints/phase3/lora/adapter.pt",
    cleaned_dir="data/cleaned",
    device="auto",
    max_new_tokens=8,
    requests_per_adapter=8,
    eval_limit=128,
    switch_iters=50,
    repeat=5,
    seed=1337,
    results_path="reports/phase9_multi_lora_results.json",
    model=None,
    tokenizer=None,
    adapter_payload=None,
    examples=None,
) -> dict:
    """Benchmark multi-LoRA routing, switching, and output equivalence."""
    if max_new_tokens < 0:
        raise ValueError(
            f"max_new_tokens must be non-negative, got {max_new_tokens}"
        )
    if requests_per_adapter < 1:
        raise ValueError(
            f"requests_per_adapter must be >= 1, got {requests_per_adapter}"
        )
    if eval_limit < 0:
        raise ValueError(f"eval_limit must be >= 0, got {eval_limit}")
    if switch_iters < 1:
        raise ValueError(f"switch_iters must be >= 1, got {switch_iters}")
    if repeat < 1:
        raise ValueError(f"repeat must be >= 1, got {repeat}")

    set_seed(seed)
    device = (
        resolve_device(device) if isinstance(device, str) else torch.device(device)
    )
    if tokenizer is None:
        tokenizer_file = Path(tokenizer_path)
        if not tokenizer_file.exists():
            raise FileNotFoundError(f"tokenizer not found: {tokenizer_file}")
        tokenizer = BPETokenizer.load(tokenizer_file)
    if model is None:
        base_model, _ = load_model(checkpoint, device)
    else:
        base_model = model
    base_model = base_model.to(device=device).eval()
    try:
        dtype = next(base_model.parameters()).dtype
    except StopIteration:
        dtype = torch.float32

    if adapter_payload is None:
        adapter_payload = load_adapter_payload(adapter_path)
    adapters = build_adapter_variants(adapter_payload, seed=seed)
    adapter_names = list(adapters)

    if examples is None:
        cleaned_path = Path(cleaned_dir)
        train_path = cleaned_path / "train.txt"
        val_path = cleaned_path / "val.txt"
        if not train_path.exists():
            raise FileNotFoundError(
                f"{train_path} not found; run `python -m tiny_llm.clean` first"
            )
        if not val_path.exists():
            raise FileNotFoundError(
                f"{val_path} not found; run `python -m tiny_llm.clean` first"
            )
        task = build_name_task(
            train_path.read_text(encoding="utf-8"),
            val_path.read_text(encoding="utf-8"),
            tokenizer,
            block_size=base_model.cfg.block_size,
            max_train=4000,
            max_eval=1000,
            seed=seed,
        )
        examples = task["eval"]
    if not examples:
        raise ValueError("no evaluation examples available")
    eval_examples = (
        list(examples[:eval_limit]) if eval_limit > 0 else list(examples)
    )

    shared_model = _make_lora_model(
        base_model, adapters["name_v1"], device, dtype
    )
    shared_server = MultiLoRAServer(
        shared_model, adapters, tokenizer=tokenizer, device=device
    )

    evaluation: dict[str, dict] = {}
    for name in adapter_names:
        shared_server.set_adapter(name)
        result = evaluate_task(
            shared_model,
            tokenizer,
            eval_examples,
            base_model.cfg.block_size,
            device,
            max_new_tokens=max_new_tokens,
        )
        evaluation[name] = {
            "accuracy": float(result["accuracy"]),
            "target_loss": float(result["target_loss"]),
            "target_perplexity": float(result["target_perplexity"]),
            "n_examples": int(len(eval_examples)),
        }

    requests = _build_requests(
        eval_examples, adapter_names, requests_per_adapter, max_new_tokens
    )

    dedicated_models: dict[str, torch.nn.Module] = {}
    dedicated_servers: dict[str, SingleAdapterServer] = {}
    for name in adapter_names:
        dedicated_model = _make_lora_model(
            base_model, adapters[name], device, dtype
        )
        dedicated_models[name] = dedicated_model
        dedicated_servers[name] = SingleAdapterServer(
            dedicated_model, tokenizer=tokenizer
        )

    with torch.no_grad():
        warmup_len = min(8, base_model.cfg.block_size)
        warmup_idx = torch.zeros((1, warmup_len), dtype=torch.long, device=device)
        for model_to_warm in [shared_model, *dedicated_models.values()]:
            model_to_warm(warmup_idx)
        if device.type == "cuda":
            torch.cuda.synchronize()

    benchmark: dict[str, dict] = {}

    shared_single_server = SingleAdapterServer(
        dedicated_models["name_v1"], tokenizer=tokenizer
    )
    shared_requests = [
        ServeRequest(
            prompt_ids=request.prompt_ids,
            adapter="name_v1",
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
            prompt_index=request.prompt_index,
        )
        for request in requests
    ]

    switch_results = None
    switch_stats = None
    grouped_results = None
    grouped_stats = None
    dedicated_results = None
    shared_results = None
    times: dict[str, list[float]] = {
        "switching": [],
        "grouped": [],
        "dedicated": [],
        "shared": [],
    }
    mode_order = ["switching", "grouped", "dedicated", "shared"]
    for repeat_index in range(repeat):
        offset = repeat_index % len(mode_order)
        order = mode_order[offset:] + mode_order[:offset]
        for mode in order:
            if mode == "switching":
                results, stats, run_times = _run_switch_mode(
                    shared_model,
                    adapters,
                    tokenizer,
                    device,
                    requests,
                    group_by_adapter=False,
                    repeat=1,
                )
                if switch_results is None:
                    switch_results, switch_stats = results, stats
                times["switching"].append(run_times[0])
            elif mode == "grouped":
                results, stats, run_times = _run_switch_mode(
                    shared_model,
                    adapters,
                    tokenizer,
                    device,
                    requests,
                    group_by_adapter=True,
                    repeat=1,
                )
                if grouped_results is None:
                    grouped_results, grouped_stats = results, stats
                times["grouped"].append(run_times[0])
            elif mode == "dedicated":
                results, run_times = _run_dedicated_mode(
                    dedicated_servers, requests, device, 1
                )
                if dedicated_results is None:
                    dedicated_results = results
                times["dedicated"].append(run_times[0])
            else:
                results, run_times = _run_shared_mode(
                    shared_single_server, shared_requests, device, 1
                )
                if shared_results is None:
                    shared_results = results
                times["shared"].append(run_times[0])

    benchmark["multi_lora_switching"] = _serve_metrics(
        switch_results,
        times["switching"][0],
        switch_stats,
        repeat_times=times["switching"],
    )
    benchmark["multi_lora_grouped"] = _serve_metrics(
        grouped_results,
        times["grouped"][0],
        grouped_stats,
        repeat_times=times["grouped"],
    )
    benchmark["single_adapter_dedicated"] = _serve_metrics(
        dedicated_results,
        times["dedicated"][0],
        repeat_times=times["dedicated"],
    )
    benchmark["single_adapter_shared"] = _serve_metrics(
        shared_results,
        times["shared"][0],
        repeat_times=times["shared"],
    )

    microbench_server = MultiLoRAServer(
        shared_model, adapters, tokenizer=tokenizer, device=device
    )
    benchmark["switch_microbench"] = _switch_microbench(
        microbench_server, iters=switch_iters
    )

    verification = {
        "switching_vs_dedicated": _verify_outputs(
            dedicated_results, switch_results, "multi_lora_switching"
        ),
        "grouped_vs_dedicated": _verify_outputs(
            dedicated_results, grouped_results, "multi_lora_grouped"
        ),
    }
    name_v1_indices = [
        i for i, request in enumerate(requests) if request.adapter == "name_v1"
    ]
    shared_vs_dedicated = _verify_outputs(
        [dedicated_results[i] for i in name_v1_indices],
        [shared_results[i] for i in name_v1_indices],
        "single_adapter_shared_vs_dedicated",
    )
    verification["shared_vs_dedicated"] = shared_vs_dedicated
    all_match = bool(
        verification["switching_vs_dedicated"]["all_match"]
        and verification["grouped_vs_dedicated"]["all_match"]
        and verification["shared_vs_dedicated"]["all_match"]
    )

    memory = shared_server.memory_bytes()
    dedicated_base_bytes = memory["base_model_bytes"] * len(adapter_names)
    dedicated_adapter_bytes = memory["adapter_bytes"]
    dedicated_total_bytes = dedicated_base_bytes + dedicated_adapter_bytes
    memory["dedicated_total_bytes"] = int(dedicated_total_bytes)
    memory["memory_saving_ratio"] = (
        float(dedicated_total_bytes / memory["total_bytes"])
        if memory["total_bytes"] > 0
        else 0.0
    )

    switch_tps = benchmark["multi_lora_switching"]["throughput_tok_s"]
    grouped_tps = benchmark["multi_lora_grouped"]["throughput_tok_s"]
    dedicated_tps = benchmark["single_adapter_dedicated"]["throughput_tok_s"]
    shared_tps = benchmark["single_adapter_shared"]["throughput_tok_s"]
    switch_ratio = _median_throughput_ratio(
        times["switching"], times["dedicated"]
    )
    grouped_ratio = _median_throughput_ratio(
        times["grouped"], times["dedicated"]
    )
    switch_ratio_medians = (
        switch_tps / dedicated_tps if dedicated_tps > 0 else 0.0
    )
    grouped_ratio_medians = (
        grouped_tps / dedicated_tps if dedicated_tps > 0 else 0.0
    )
    mean_switch_ms = benchmark["switch_microbench"]["mean_ms"]
    summary = {
        "device": str(device),
        "num_adapters": int(len(adapter_names)),
        "num_requests": int(len(requests)),
        "requests_per_adapter": int(requests_per_adapter),
        "max_new_tokens": int(max_new_tokens),
        "multi_lora_switch_throughput_tok_s": float(switch_tps),
        "multi_lora_grouped_throughput_tok_s": float(grouped_tps),
        "single_adapter_dedicated_throughput_tok_s": float(dedicated_tps),
        "single_adapter_shared_throughput_tok_s": float(shared_tps),
        "switch_throughput_ratio_vs_dedicated": float(switch_ratio),
        "grouped_throughput_ratio_vs_dedicated": float(grouped_ratio),
        "switch_throughput_ratio_of_medians": float(switch_ratio_medians),
        "grouped_throughput_ratio_of_medians": float(grouped_ratio_medians),
        "switch_count_interleaved": int(
            benchmark["multi_lora_switching"]["switches"]
        ),
        "switch_count_grouped": int(
            benchmark["multi_lora_grouped"]["switches"]
        ),
        "mean_switch_ms": float(mean_switch_ms),
        "switch_overhead_fraction": float(
            benchmark["multi_lora_switching"]["switch_overhead_fraction"]
        ),
        "outputs_match": bool(all_match),
        "exact_match_rate": float(
            verification["switching_vs_dedicated"]["exact_match_rate"]
        ),
        "memory_saving_ratio": float(memory["memory_saving_ratio"]),
        "name_v1_accuracy": float(evaluation["name_v1"]["accuracy"]),
        "name_half_accuracy": float(evaluation["name_half"]["accuracy"]),
        "name_strong_accuracy": float(evaluation["name_strong"]["accuracy"]),
        "name_perturbed_accuracy": float(
            evaluation["name_perturbed"]["accuracy"]
        ),
    }
    verdict = (
        f"{len(adapter_names)} LoRA adapters served from one base model: "
        f"{verification['switching_vs_dedicated']['exact_match_count']}/"
        f"{len(requests)} outputs match single-adapter runs; "
        f"{memory['memory_saving_ratio']:.2f}x less model memory; "
        f"switch overhead {mean_switch_ms:.3f} ms/switch "
        f"({100.0 * benchmark['multi_lora_switching']['switch_overhead_fraction']:.2f}% "
        f"of serving time); measured throughput switching {switch_tps:.1f}, "
        f"dedicated {dedicated_tps:.1f}, grouped {grouped_tps:.1f}, "
        f"shared {shared_tps:.1f} tok/s (paired median switching/dedicated "
        f"ratio {switch_ratio:.2f}x; shared-GPU run-to-run noise) on {device}."
    )

    samples = []
    for i in range(min(8, len(requests))):
        request = requests[i]
        result = switch_results[i]
        samples.append(
            {
                "adapter": request.adapter,
                "prompt_index": request.prompt_index,
                "prompt": tokenizer.decode(request.prompt_ids)[:200],
                "output_ids": list(result.output_ids),
                "output_text": result.text,
                "switched": bool(result.switched),
                "switch_ms": float(result.switch_s * 1000.0),
                "generate_ms": float(result.generate_s * 1000.0),
            }
        )

    config = {
        "checkpoint": str(checkpoint),
        "tokenizer": str(tokenizer_path),
        "adapter": str(adapter_path),
        "cleaned_dir": str(cleaned_dir),
        "device": str(device),
        "max_new_tokens": int(max_new_tokens),
        "requests_per_adapter": int(requests_per_adapter),
        "eval_limit": int(eval_limit),
        "eval_examples": int(len(eval_examples)),
        "eval_available": int(len(examples)),
        "switch_iters": int(switch_iters),
        "repeat": int(repeat),
        "seed": int(seed),
    }
    adapter_info = {
        name: {
            "description": spec.description,
            "derived_from": spec.derived_from,
            "scale": float(spec.scale),
            "config": spec.config,
            "params": int(spec.num_params()),
            "bytes": int(spec.memory_bytes()),
        }
        for name, spec in adapters.items()
    }
    results = {
        "verdict": verdict,
        "summary": summary,
        "config": config,
        "adapters": adapter_info,
        "evaluation": evaluation,
        "benchmark": benchmark,
        "verification": verification,
        "memory": memory,
        "samples": samples,
        "notes": (
            "One LoRA-wrapped base model holds all adapters in memory; "
            "per-request switching copies the adapter's A/B tensors into the "
            "shared LoRALinear modules (skipped when the adapter is already "
            "active). name_half, name_strong, and name_perturbed are derived "
            "deterministically from the Phase 3 adapter in memory (B scaled "
            "or perturbed) so no extra checkpoint files are written. "
            "single_adapter_dedicated uses one model per adapter with no "
            "switching; single_adapter_shared serves every request with "
            "name_v1 on one model. Outputs are compared token-for-token "
            "against the dedicated single-adapter runs. Modes are timed in "
            "rotated order across repeat runs; throughput is the median over "
            "repeats and the throughput ratios are medians of per-repeat "
            "paired ratios. On a shared GPU the mode-to-mode ratios still "
            "include contention noise, while the switch microbenchmark and "
            "switch_overhead_fraction isolate the adapter-switch cost."
        ),
    }
    results_file = Path(results_path)
    results_file.parent.mkdir(parents=True, exist_ok=True)
    with results_file.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Multi-LoRA serving benchmark for tiny-llm."
    )
    parser.add_argument(
        "--checkpoint", default="checkpoints/phase2/clean/best.pt"
    )
    parser.add_argument("--tokenizer", default="data/phase2/tokenizer.json")
    parser.add_argument(
        "--adapter", default="checkpoints/phase3/lora/adapter.pt"
    )
    parser.add_argument("--cleaned-dir", default="data/cleaned")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--requests-per-adapter", type=int, default=8)
    parser.add_argument("--eval-limit", type=int, default=128)
    parser.add_argument("--switch-iters", type=int, default=50)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--results", default="reports/phase9_multi_lora_results.json"
    )
    return parser


def _write_blocked_results(results_path, blocker: str) -> None:
    results = {
        "verdict": f"blocked: {blocker}",
        "summary": {"blocked": True, "blocker": str(blocker)},
        "blocked": True,
        "blocker": str(blocker),
        "config": {},
    }
    path = Path(results_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        results = run_multi_lora_benchmark(
            checkpoint=args.checkpoint,
            tokenizer_path=args.tokenizer,
            adapter_path=args.adapter,
            cleaned_dir=args.cleaned_dir,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            requests_per_adapter=args.requests_per_adapter,
            eval_limit=args.eval_limit,
            switch_iters=args.switch_iters,
            repeat=args.repeat,
            seed=args.seed,
            results_path=args.results,
        )
    except (FileNotFoundError, ValueError) as exc:
        _write_blocked_results(args.results, str(exc))
        raise SystemExit(f"error: {exc}") from None
    summary = results["summary"]
    print(f"device: {summary['device']}")
    print(
        f"adapters: {summary['num_adapters']} "
        f"({', '.join(results['adapters'])})"
    )
    print(
        f"throughput: switching={summary['multi_lora_switch_throughput_tok_s']:.2f} tok/s, "
        f"grouped={summary['multi_lora_grouped_throughput_tok_s']:.2f} tok/s, "
        f"dedicated={summary['single_adapter_dedicated_throughput_tok_s']:.2f} tok/s, "
        f"shared={summary['single_adapter_shared_throughput_tok_s']:.2f} tok/s"
    )
    print(
        f"switches: interleaved={summary['switch_count_interleaved']}, "
        f"grouped={summary['switch_count_grouped']}, "
        f"mean_switch_ms={summary['mean_switch_ms']:.3f}"
    )
    print(
        f"outputs_match={summary['outputs_match']} "
        f"(exact_match_rate={summary['exact_match_rate']:.3f}), "
        f"memory_saving={summary['memory_saving_ratio']:.2f}x"
    )
    print(
        "accuracy: "
        + ", ".join(
            f"{name}={evaluation['accuracy']:.3f}"
            for name, evaluation in results["evaluation"].items()
        )
    )
    print(f"results written to {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
