"""QLoRA: NF4 blockwise base weights plus LoRA adapters for tiny-llm.

The base linear weights are quantized to 4-bit NormalFloat (NF4): each block
of ``block_size`` weights is divided by its absmax and mapped to the nearest
of 16 normal-distribution quantile levels, packed two codes per uint8 byte.
With ``double_quant=True`` the per-block absmax values are themselves
quantized to 8-bit with a second-level absmax per ``double_quant_block_size``
blocks, cutting scale storage roughly 4x.

LoRA adapters reuse :class:`tiny_llm.lora.LoRALinear` on top of the frozen
NF4 base layers, so the trainable parameters, state-dict helpers, and merge
path are the same as standard LoRA. The CLI trains QLoRA and standard LoRA on
the name-extraction task with the same seed and budget, compares accuracy and
target loss, reports memory, and writes ``reports/phase9_qlora_results.json``.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .finetune import _lr_at_step, evaluate_task
from .generate import load_model
from .lora import (
    LoRALinear,
    apply_lora,
    count_trainable_params,
    lora_parameters,
)
from .quantize import model_memory_bytes
from .tasks import build_name_task
from .tokenizer import BPETokenizer
from .utils import resolve_device, set_seed

_SCALE_EPS = 1e-8

NF4_CODEBOOK = torch.tensor(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ],
    dtype=torch.float32,
)


def _validate_block_size(block_size: int, name: str = "block_size") -> int:
    if (
        isinstance(block_size, bool)
        or not isinstance(block_size, int)
        or block_size <= 0
    ):
        raise ValueError(f"{name} must be a positive int, got {block_size!r}")
    return int(block_size)


def nf4_quantize(
    weight: torch.Tensor,
    block_size: int = 64,
    double_quant: bool = False,
    double_quant_block_size: int = 256,
) -> dict:
    """Quantize a weight tensor to blockwise NF4.

    Returns a dict with packed ``qweight`` (uint8, two 4-bit codes per byte),
    ``absmax`` (float32 per block, or uint8 quantized scales when
    ``double_quant`` is set), ``nested_absmax`` (float32 per double-quant
    group or ``None``), and the metadata needed to reconstruct the shape.
    """
    block_size = _validate_block_size(block_size)
    double_quant_block_size = _validate_block_size(
        double_quant_block_size, "double_quant_block_size"
    )
    w = weight.detach().float().reshape(-1)
    numel = int(w.numel())
    if numel == 0:
        raise ValueError("cannot quantize an empty weight tensor")
    n_blocks = math.ceil(numel / block_size)
    padded = n_blocks * block_size
    if padded > numel:
        w = F.pad(w, (0, padded - numel))
    blocks = w.reshape(n_blocks, block_size)
    absmax = blocks.abs().amax(dim=1)
    safe_absmax = absmax.clamp(min=_SCALE_EPS)
    normalized = (blocks / safe_absmax.unsqueeze(1)).clamp(-1.0, 1.0)
    codebook = NF4_CODEBOOK.to(device=normalized.device)
    boundaries = (codebook[:-1] + codebook[1:]) / 2.0
    indices = torch.bucketize(normalized.contiguous(), boundaries).reshape(-1)
    if indices.numel() % 2:
        indices = F.pad(indices, (0, 1), value=7)
    low = indices[0::2].to(torch.uint8)
    high = indices[1::2].to(torch.uint8)
    packed = (low | (high << 4)).contiguous()

    if double_quant:
        n_groups = math.ceil(n_blocks / double_quant_block_size)
        padded_blocks = n_groups * double_quant_block_size
        padded_absmax = absmax
        if padded_blocks > n_blocks:
            padded_absmax = F.pad(absmax, (0, padded_blocks - n_blocks))
        grouped = padded_absmax.reshape(n_groups, double_quant_block_size)
        nested_absmax = (grouped.abs().amax(dim=1) / 127.0).clamp(
            min=_SCALE_EPS
        )
        q_absmax = (
            torch.round(grouped / nested_absmax.unsqueeze(1))
            .clamp(0, 127)
            .to(torch.uint8)
            .reshape(-1)
            .contiguous()
        )
        nested_absmax = nested_absmax.float().contiguous()
    else:
        q_absmax = absmax.float().contiguous()
        nested_absmax = None

    return {
        "qweight": packed,
        "absmax": q_absmax,
        "nested_absmax": nested_absmax,
        "shape": tuple(weight.shape),
        "numel": numel,
        "block_size": block_size,
        "n_blocks": n_blocks,
        "double_quant": bool(double_quant),
        "double_quant_block_size": double_quant_block_size,
    }


def nf4_dequantize(
    qweight: torch.Tensor,
    absmax: torch.Tensor,
    nested_absmax: torch.Tensor | None,
    shape: tuple[int, ...],
    block_size: int = 64,
    double_quant: bool = False,
    double_quant_block_size: int = 256,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reconstruct a float tensor from blockwise NF4 storage."""
    block_size = _validate_block_size(block_size)
    double_quant_block_size = _validate_block_size(
        double_quant_block_size, "double_quant_block_size"
    )
    numel = 1
    for dim in shape:
        numel *= int(dim)
    n_blocks = math.ceil(numel / block_size)
    low = (qweight & 0x0F).to(torch.long)
    high = (qweight >> 4).to(torch.long)
    indices = torch.stack((low, high), dim=-1).reshape(-1)[:numel]
    padded = n_blocks * block_size
    if padded > numel:
        indices = F.pad(indices, (0, padded - numel), value=7)
    codebook = NF4_CODEBOOK.to(device=qweight.device, dtype=torch.float32)
    values = codebook[indices].reshape(n_blocks, block_size)
    if double_quant:
        if nested_absmax is None:
            raise ValueError("nested_absmax is required for double quantization")
        q_scales = absmax.reshape(-1).float()
        nested = nested_absmax.reshape(-1).float()
        scales = (
            q_scales * nested.repeat_interleave(double_quant_block_size)
        )[:n_blocks]
    else:
        scales = absmax.reshape(-1).float()[:n_blocks]
    dequantized = (values * scales.unsqueeze(1)).reshape(-1)[:numel]
    return dequantized.reshape(shape).to(dtype=dtype)


class NF4Linear(nn.Module):
    """Frozen linear layer with blockwise NF4 base weights."""

    def __init__(
        self,
        linear: nn.Linear,
        block_size: int = 64,
        double_quant: bool = False,
        double_quant_block_size: int = 256,
    ) -> None:
        super().__init__()
        block_size = _validate_block_size(block_size)
        double_quant_block_size = _validate_block_size(
            double_quant_block_size, "double_quant_block_size"
        )
        weight = linear.weight.detach()
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        self.block_size = block_size
        self.double_quant = bool(double_quant)
        self.double_quant_block_size = double_quant_block_size
        self.shape = tuple(weight.shape)
        self.numel = int(weight.numel())
        quantized = nf4_quantize(
            weight,
            block_size=block_size,
            double_quant=double_quant,
            double_quant_block_size=double_quant_block_size,
        )
        self.n_blocks = int(quantized["n_blocks"])
        self.register_buffer("qweight", quantized["qweight"])
        self.register_buffer("absmax", quantized["absmax"])
        self.register_buffer("nested_absmax", quantized["nested_absmax"])
        bias = linear.bias.detach().clone() if linear.bias is not None else None
        self.register_buffer("bias", bias)

    @property
    def weight(self) -> torch.Tensor:
        return dequantize_weight(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype if x.is_floating_point() else torch.float32
        weight = dequantize_weight(self).to(dtype=dtype)
        bias = self.bias.to(dtype=dtype) if self.bias is not None else None
        return F.linear(x, weight, bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"block_size={self.block_size}, double_quant={self.double_quant}"
        )


def dequantize_weight(module: NF4Linear) -> torch.Tensor:
    """Reconstruct the (out_features, in_features) float32 weight."""
    return nf4_dequantize(
        module.qweight,
        module.absmax,
        module.nested_absmax,
        module.shape,
        block_size=module.block_size,
        double_quant=module.double_quant,
        double_quant_block_size=module.double_quant_block_size,
    )


def apply_nf4(
    model: nn.Module,
    target_modules: tuple[str, ...] | None = None,
    block_size: int = 64,
    double_quant: bool = False,
    double_quant_block_size: int = 256,
) -> nn.Module:
    """Replace matching ``nn.Linear`` modules with ``NF4Linear`` in place.

    When ``target_modules`` is ``None`` every ``nn.Linear`` is quantized;
    otherwise only children whose attribute name is in ``target_modules``.
    """
    block_size = _validate_block_size(block_size)
    double_quant_block_size = _validate_block_size(
        double_quant_block_size, "double_quant_block_size"
    )
    targets = None if target_modules is None else tuple(target_modules)
    replacements: list[tuple[nn.Module, str, nn.Linear]] = []
    for module in model.modules():
        for child_name, child in module.named_children():
            if isinstance(child, nn.Linear) and (
                targets is None or child_name in targets
            ):
                replacements.append((module, child_name, child))
    memo: dict[int, NF4Linear] = {}
    for parent, child_name, child in replacements:
        key = id(child)
        if key not in memo:
            memo[key] = NF4Linear(
                child,
                block_size=block_size,
                double_quant=double_quant,
                double_quant_block_size=double_quant_block_size,
            )
        setattr(parent, child_name, memo[key])
    return model


def apply_qlora(
    model: nn.Module,
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    target_modules: tuple[str, ...] = ("qkv", "proj", "fc"),
    block_size: int = 64,
    double_quant: bool = True,
    double_quant_block_size: int = 256,
) -> nn.Module:
    """Quantize all linears to NF4 and wrap LoRA targets in ``LoRALinear``.

    All parameters are frozen except the LoRA ``A``/``B`` matrices. Returns
    ``model``.
    """
    apply_nf4(
        model,
        target_modules=None,
        block_size=block_size,
        double_quant=double_quant,
        double_quant_block_size=double_quant_block_size,
    )
    targets = tuple(target_modules)
    replacements: list[tuple[nn.Module, str, NF4Linear]] = []
    for module in model.modules():
        for child_name, child in module.named_children():
            if child_name in targets and isinstance(child, NF4Linear):
                replacements.append((module, child_name, child))
    for parent, child_name, child in replacements:
        lora = LoRALinear(child, r=r, alpha=alpha, dropout=dropout)
        lora.train(parent.training)
        setattr(parent, child_name, lora)

    for param in model.parameters():
        param.requires_grad = False
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.A.requires_grad = True
            module.B.requires_grad = True
    return model


def memory_summary(model: nn.Module) -> dict:
    """Report total, NF4, and LoRA storage bytes plus trainable parameters.

    ``total_params`` counts logical parameters: fp32 parameters (embeddings,
    norms, LoRA adapters) plus the weights represented by NF4 buffers.
    """
    total_bytes = int(model_memory_bytes(model))
    nf4_modules = [m for m in model.modules() if isinstance(m, NF4Linear)]
    nf4_bytes = 0
    seen: set[int] = set()
    for module in nf4_modules:
        for tensor in (*module.parameters(), *module.buffers()):
            key = id(tensor)
            if key in seen:
                continue
            seen.add(key)
            nf4_bytes += tensor.numel() * tensor.element_size()
    lora_modules = [m for m in model.modules() if isinstance(m, LoRALinear)]
    lora_bytes = 0
    for module in lora_modules:
        lora_bytes += module.A.numel() * module.A.element_size()
        lora_bytes += module.B.numel() * module.B.element_size()
    fp32_params = sum(p.numel() for p in model.parameters())
    nf4_weight_numel = sum(module.numel for module in nf4_modules)
    total_params = fp32_params + nf4_weight_numel
    trainable_params = count_trainable_params(model)
    return {
        "total_bytes": total_bytes,
        "nf4_bytes": int(nf4_bytes),
        "lora_bytes": int(lora_bytes),
        "nf4_layers": len(nf4_modules),
        "lora_layers": len(lora_modules),
        "nf4_weight_numel": int(nf4_weight_numel),
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "trainable_fraction": (
            float(trainable_params / total_params) if total_params else 0.0
        ),
    }


def _make_batch(batch: list[dict], device: torch.device):
    max_len = max(
        max(len(example["input_ids"]), len(example["labels"]))
        for example in batch
    )
    x = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
    y = torch.full((len(batch), max_len), -100, dtype=torch.long, device=device)
    for i, example in enumerate(batch):
        ids = example["input_ids"]
        lbl = example["labels"]
        x[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        y[i, : len(lbl)] = torch.tensor(lbl, dtype=torch.long, device=device)
    return x, y


def _train_adapter(
    model,
    train_examples: list[dict],
    eval_examples: list[dict],
    tokenizer,
    block_size: int,
    device: torch.device,
    lr: float,
    weight_decay: float,
    steps: int,
    batch_size: int,
    eval_interval: int,
    max_new_tokens: int,
    seed: int,
    baseline_eval: dict,
) -> dict:
    """Train the trainable LoRA parameters of ``model`` on the name task."""
    params = lora_parameters(model)
    set_seed(seed)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(seed)
    order: list[int] = []
    order_pos = 0

    def sample_batch() -> list[dict]:
        nonlocal order, order_pos
        chosen: list[int] = []
        while len(chosen) < batch_size:
            if order_pos >= len(order):
                order = torch.randperm(
                    len(train_examples), generator=generator
                ).tolist()
                order_pos = 0
            take = min(batch_size - len(chosen), len(order) - order_pos)
            chosen.extend(order[order_pos : order_pos + take])
            order_pos += take
        return [train_examples[i] for i in chosen]

    curve: list[dict] = [
        {
            "step": 0,
            "eval_accuracy": float(baseline_eval["accuracy"]),
            "eval_loss": float(baseline_eval["target_loss"]),
            "train_loss": None,
        }
    ]
    best_accuracy = -1.0
    best_loss = float("inf")
    best_step = 0
    best_state: dict[str, torch.Tensor] | None = None

    def adapter_state() -> dict[str, torch.Tensor]:
        return {
            name: param.detach().cpu().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    running_loss = 0.0
    running_count = 0
    model.train()
    for step in range(steps):
        step_lr = _lr_at_step(step, steps, lr)
        for group in optimizer.param_groups:
            group["lr"] = step_lr
        optimizer.zero_grad(set_to_none=True)
        batch = sample_batch()
        x, y = _make_batch(batch, device)
        logits, _ = model(x)
        vocab_size = logits.size(-1)
        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, vocab_size),
            y[:, 1:].reshape(-1),
            ignore_index=-100,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        running_loss += float(loss.detach().item())
        running_count += 1

        step_num = step + 1
        if (eval_interval > 0 and step_num % eval_interval == 0) or (
            step_num == steps
        ):
            eval_result = evaluate_task(
                model,
                tokenizer,
                eval_examples,
                block_size,
                device,
                max_new_tokens=max_new_tokens,
            )
            model.train()
            train_loss = (
                running_loss / running_count if running_count > 0 else None
            )
            running_loss = 0.0
            running_count = 0
            curve.append(
                {
                    "step": step_num,
                    "eval_accuracy": float(eval_result["accuracy"]),
                    "eval_loss": float(eval_result["target_loss"]),
                    "train_loss": (
                        float(train_loss) if train_loss is not None else None
                    ),
                }
            )
            improved = (
                best_state is None
                or eval_result["accuracy"] > best_accuracy
                or (
                    eval_result["accuracy"] == best_accuracy
                    and eval_result["target_loss"] < best_loss
                )
            )
            if improved:
                best_accuracy = float(eval_result["accuracy"])
                best_loss = float(eval_result["target_loss"])
                best_step = step_num
                best_state = adapter_state()

    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    model.eval()
    final_eval = evaluate_task(
        model,
        tokenizer,
        eval_examples,
        block_size,
        device,
        max_new_tokens=max_new_tokens,
    )
    return {
        "best_step": int(best_step),
        "accuracy": float(final_eval["accuracy"]),
        "target_loss": float(final_eval["target_loss"]),
        "target_perplexity": float(final_eval["target_perplexity"]),
        "curve": curve,
        "predictions": final_eval["predictions"],
    }


def run_qlora(
    base_checkpoint="checkpoints/phase2/clean/best.pt",
    tokenizer_path="data/phase2/tokenizer.json",
    cleaned_dir="data/cleaned",
    results_path="reports/phase9_qlora_results.json",
    lora_r: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.0,
    target_modules: tuple[str, ...] = ("qkv", "proj", "fc"),
    nf4_block_size: int = 64,
    double_quant: bool = True,
    double_quant_block_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    steps: int = 600,
    batch_size: int = 16,
    eval_interval: int = 100,
    max_train: int = 4000,
    max_eval: int = 1000,
    max_new_tokens: int = 8,
    seed: int = 1337,
    device: str = "auto",
) -> dict:
    """Train QLoRA and standard LoRA on the name task and compare them."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if eval_interval < 0:
        raise ValueError(f"eval_interval must be >= 0, got {eval_interval}")
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
    nf4_block_size = _validate_block_size(nf4_block_size, "nf4_block_size")
    double_quant_block_size = _validate_block_size(
        double_quant_block_size, "double_quant_block_size"
    )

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
    train_text = train_path.read_text(encoding="utf-8")
    val_text = val_path.read_text(encoding="utf-8")

    tokenizer_file = Path(tokenizer_path)
    if not tokenizer_file.exists():
        raise FileNotFoundError(
            f"tokenizer not found: {tokenizer_file}; "
            "run `python -m tiny_llm.experiment` first or pass --tokenizer"
        )
    tokenizer = BPETokenizer.load(tokenizer_file)

    device_obj = resolve_device(device)
    set_seed(seed)
    base_model, _ = load_model(base_checkpoint, device_obj)
    block_size = base_model.cfg.block_size

    task = build_name_task(
        train_text,
        val_text,
        tokenizer,
        block_size=block_size,
        max_train=max_train,
        max_eval=max_eval,
        seed=seed,
    )
    train_examples = task["train"]
    eval_examples = task["eval"]
    if not train_examples:
        raise ValueError("name task produced no training examples")
    if not eval_examples:
        raise ValueError("name task produced no eval examples")

    baseline = evaluate_task(
        base_model,
        tokenizer,
        eval_examples,
        block_size,
        device_obj,
        max_new_tokens=max_new_tokens,
    )

    fp32_base_bytes = int(model_memory_bytes(base_model))
    base_params = int(sum(p.numel() for p in base_model.parameters()))
    nf4_single = copy.deepcopy(base_model)
    apply_nf4(
        nf4_single,
        target_modules=None,
        block_size=nf4_block_size,
        double_quant=False,
        double_quant_block_size=double_quant_block_size,
    )
    nf4_single_bytes = int(model_memory_bytes(nf4_single))
    del nf4_single
    nf4_double = copy.deepcopy(base_model)
    apply_nf4(
        nf4_double,
        target_modules=None,
        block_size=nf4_block_size,
        double_quant=True,
        double_quant_block_size=double_quant_block_size,
    )
    nf4_double_bytes = int(model_memory_bytes(nf4_double))
    del nf4_double

    set_seed(seed)
    qlora_model = copy.deepcopy(base_model)
    apply_qlora(
        qlora_model,
        r=lora_r,
        alpha=lora_alpha,
        dropout=lora_dropout,
        target_modules=tuple(target_modules),
        block_size=nf4_block_size,
        double_quant=double_quant,
        double_quant_block_size=double_quant_block_size,
    )
    qlora_memory = memory_summary(qlora_model)
    qlora_memory["trainable_fraction"] = float(
        qlora_memory["trainable_params"]
        / (base_params + qlora_memory["trainable_params"])
    )

    set_seed(seed)
    lora_model = copy.deepcopy(base_model)
    apply_lora(
        lora_model,
        r=lora_r,
        alpha=lora_alpha,
        dropout=lora_dropout,
        target_modules=tuple(target_modules),
    )
    lora_memory = memory_summary(lora_model)
    lora_memory["trainable_fraction"] = float(
        lora_memory["trainable_params"]
        / (base_params + lora_memory["trainable_params"])
    )

    qlora_result = _train_adapter(
        qlora_model,
        train_examples,
        eval_examples,
        tokenizer,
        block_size,
        device_obj,
        lr=lr,
        weight_decay=weight_decay,
        steps=steps,
        batch_size=batch_size,
        eval_interval=eval_interval,
        max_new_tokens=max_new_tokens,
        seed=seed,
        baseline_eval=baseline,
    )
    lora_result = _train_adapter(
        lora_model,
        train_examples,
        eval_examples,
        tokenizer,
        block_size,
        device_obj,
        lr=lr,
        weight_decay=weight_decay,
        steps=steps,
        batch_size=batch_size,
        eval_interval=eval_interval,
        max_new_tokens=max_new_tokens,
        seed=seed,
        baseline_eval=baseline,
    )

    qlora_accuracy = float(qlora_result["accuracy"])
    lora_accuracy = float(lora_result["accuracy"])
    qlora_loss = float(qlora_result["target_loss"])
    lora_loss = float(lora_result["target_loss"])
    base_memory_reduction = (
        float(fp32_base_bytes / nf4_double_bytes)
        if nf4_double_bytes > 0
        else 0.0
    )
    qlora_memory_reduction = (
        float(fp32_base_bytes / qlora_memory["total_bytes"])
        if qlora_memory["total_bytes"] > 0
        else 0.0
    )

    samples = []
    for i, example in enumerate(eval_examples[:8]):
        gold = example["answer"]
        baseline_prediction = baseline["predictions"][i]
        qlora_prediction = qlora_result["predictions"][i]
        lora_prediction = lora_result["predictions"][i]
        samples.append(
            {
                "prompt": example["prompt"][:200],
                "gold": gold,
                "baseline_prediction": baseline_prediction,
                "qlora_prediction": qlora_prediction,
                "lora_prediction": lora_prediction,
                "baseline_correct": baseline_prediction.lower() == gold.lower(),
                "qlora_correct": qlora_prediction.lower() == gold.lower(),
                "lora_correct": lora_prediction.lower() == gold.lower(),
            }
        )

    stats = task["stats"]
    summary = {
        "qlora_accuracy": qlora_accuracy,
        "lora_accuracy": lora_accuracy,
        "qlora_target_loss": qlora_loss,
        "lora_target_loss": lora_loss,
        "qlora_target_perplexity": float(qlora_result["target_perplexity"]),
        "lora_target_perplexity": float(lora_result["target_perplexity"]),
        "qlora_best_step": int(qlora_result["best_step"]),
        "lora_best_step": int(lora_result["best_step"]),
        "accuracy_delta": float(qlora_accuracy - lora_accuracy),
        "target_loss_delta": float(qlora_loss - lora_loss),
        "fp32_base_memory_bytes": fp32_base_bytes,
        "nf4_single_quant_memory_bytes": nf4_single_bytes,
        "nf4_double_quant_memory_bytes": nf4_double_bytes,
        "qlora_total_memory_bytes": int(qlora_memory["total_bytes"]),
        "lora_total_memory_bytes": int(lora_memory["total_bytes"]),
        "base_memory_reduction": base_memory_reduction,
        "qlora_memory_reduction": qlora_memory_reduction,
        "qlora_trainable_params": int(qlora_memory["trainable_params"]),
        "lora_trainable_params": int(lora_memory["trainable_params"]),
        "qlora_trainable_fraction": float(qlora_memory["trainable_fraction"]),
        "lora_trainable_fraction": float(lora_memory["trainable_fraction"]),
    }
    verdict = (
        f"QLoRA ({'NF4 double-quant' if double_quant else 'NF4'}) accuracy "
        f"{qlora_accuracy:.1%} vs LoRA {lora_accuracy:.1%}; target loss "
        f"{qlora_loss:.4f} vs {lora_loss:.4f}; base memory "
        f"{nf4_double_bytes / 1e6:.2f} MB vs fp32 "
        f"{fp32_base_bytes / 1e6:.2f} MB ({base_memory_reduction:.2f}x)."
    )

    results = {
        "verdict": verdict,
        "summary": summary,
        "config": {
            "base_checkpoint": str(base_checkpoint),
            "tokenizer": str(tokenizer_path),
            "cleaned_dir": str(cleaned_dir),
            "lora_r": int(lora_r),
            "lora_alpha": float(lora_alpha),
            "lora_dropout": float(lora_dropout),
            "target_modules": [str(m) for m in target_modules],
            "nf4_block_size": int(nf4_block_size),
            "double_quant": bool(double_quant),
            "double_quant_block_size": int(double_quant_block_size),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "steps": int(steps),
            "batch_size": int(batch_size),
            "eval_interval": int(eval_interval),
            "max_train": int(max_train),
            "max_eval": int(max_eval),
            "max_new_tokens": int(max_new_tokens),
            "seed": int(seed),
            "device": str(device_obj),
        },
        "task": {
            "name": "name_extraction",
            "question": str(task["question"]),
            "n_train": int(stats["n_train"]),
            "n_eval": int(stats["n_eval"]),
            "avg_prompt_tokens": float(stats["avg_prompt_tokens"]),
            "avg_target_tokens": float(stats["avg_target_tokens"]),
            "unique_train_names": int(stats["unique_train_names"]),
            "unique_eval_names": int(stats["unique_eval_names"]),
            "majority_name": str(stats["majority_name"]),
            "majority_baseline_accuracy": float(
                stats["majority_baseline_accuracy"]
            ),
        },
        "baseline": {
            "accuracy": float(baseline["accuracy"]),
            "target_loss": float(baseline["target_loss"]),
            "target_perplexity": float(baseline["target_perplexity"]),
        },
        "qlora": qlora_result,
        "lora": lora_result,
        "comparison": {
            "accuracy_delta": float(qlora_accuracy - lora_accuracy),
            "accuracy_gain_pct_points": float(
                100.0 * (qlora_accuracy - lora_accuracy)
            ),
            "target_loss_delta": float(qlora_loss - lora_loss),
            "target_perplexity_ratio": (
                float(
                    qlora_result["target_perplexity"]
                    / lora_result["target_perplexity"]
                )
                if lora_result["target_perplexity"] != 0.0
                else 0.0
            ),
        },
        "memory": {
            "fp32_base_bytes": fp32_base_bytes,
            "nf4_single_quant_base_bytes": nf4_single_bytes,
            "nf4_double_quant_base_bytes": nf4_double_bytes,
            "nf4_single_quant_reduction": (
                float(fp32_base_bytes / nf4_single_bytes)
                if nf4_single_bytes > 0
                else 0.0
            ),
            "nf4_double_quant_reduction": base_memory_reduction,
            "qlora": qlora_memory,
            "lora": lora_memory,
        },
        "samples": samples,
    }

    results_file = Path(results_path)
    results_file.parent.mkdir(parents=True, exist_ok=True)
    results_file.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("Phase 9 QLoRA vs LoRA summary")
    print(f"{'metric':<24}{'qlora':>12}{'lora':>12}")
    print(f"{'accuracy':<24}{qlora_accuracy:>12.4f}{lora_accuracy:>12.4f}")
    print(f"{'target loss':<24}{qlora_loss:>12.4f}{lora_loss:>12.4f}")
    print(
        f"{'target perplexity':<24}"
        f"{qlora_result['target_perplexity']:>12.4f}"
        f"{lora_result['target_perplexity']:>12.4f}"
    )
    print(
        f"{'trainable params':<24}"
        f"{qlora_memory['trainable_params']:>12,}"
        f"{lora_memory['trainable_params']:>12,}"
    )
    print(
        f"base memory: fp32 {fp32_base_bytes / 1e6:.3f} MB, "
        f"NF4 {nf4_single_bytes / 1e6:.3f} MB, "
        f"NF4 double-quant {nf4_double_bytes / 1e6:.3f} MB "
        f"({base_memory_reduction:.2f}x)"
    )
    print(f"results: {results_file}")
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train QLoRA (NF4 + LoRA) and compare with standard LoRA."
    )
    parser.add_argument(
        "--base-checkpoint", default="checkpoints/phase2/clean/best.pt"
    )
    parser.add_argument("--tokenizer", default="data/phase2/tokenizer.json")
    parser.add_argument("--cleaned-dir", default="data/cleaned")
    parser.add_argument("--results", default="reports/phase9_qlora_results.json")
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--nf4-block-size", type=int, default=64)
    parser.add_argument(
        "--no-double-quant",
        dest="double_quant",
        action="store_false",
        default=True,
    )
    parser.add_argument("--double-quant-block-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--max-train", type=int, default=4000)
    parser.add_argument("--max-eval", type=int, default=1000)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="auto")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_qlora(
            base_checkpoint=args.base_checkpoint,
            tokenizer_path=args.tokenizer,
            cleaned_dir=args.cleaned_dir,
            results_path=args.results,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            nf4_block_size=args.nf4_block_size,
            double_quant=args.double_quant,
            double_quant_block_size=args.double_quant_block_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            steps=args.steps,
            batch_size=args.batch_size,
            eval_interval=args.eval_interval,
            max_train=args.max_train,
            max_eval=args.max_eval,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
            device=args.device,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
