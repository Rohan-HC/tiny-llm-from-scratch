"""Advanced quantization: AWQ-like int4, GPTQ-like int4, and FP8 simulation.

Three families are implemented on top of the Phase 4 weight-only quantizer:

- AWQ-like activation-aware int4: per-input-channel scales are estimated from
  calibration activations (mean absolute activation raised to ``alpha`` and
  normalized to geometric mean 1), folded into the weight before group-wise
  symmetric int4 quantization. At inference the activation is divided by the
  same per-channel scale and multiplied by the dequantized scaled weight.
- GPTQ-like error-compensated int4: layers are quantized sequentially. For
  each linear layer the calibration input Hessian ``H = 2 X^T X / N`` is
  accumulated, damped, and inverted with a Cholesky factorization. Group
  scales are fixed per group, columns are quantized sequentially, and each
  column's error is propagated to the remaining columns through the
  upper-triangular Cholesky factor of the inverse Hessian (the standard GPTQ
  error-compensation update). This is a simplified GPTQ: the Hessian is
  per-layer and group scales are recomputed from the compensated weights, but
  there is no act-order reordering or cross-layer Hessian.
- FP8 simulation: float8 e4m3fn quantization of weights and activations with
  per-tensor or per-channel scales. ``torch.float8_e4m3fn`` is used when
  available; otherwise a 127-entry e4m3fn value table performs nearest-value
  simulation.

The CLI measures memory, validation loss, and cached-generation speed for
fp32, int4 RTN, AWQ int4, GPTQ int4, and two FP8 configurations, and writes
``reports/phase9_quant_advanced_results.json``.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import BinaryDataset
from .generate import load_model
from .kv_cache import generate_cached
from .quantize import _pack_int4, model_memory_bytes, quantize_model
from .utils import resolve_device, set_seed

_SCALE_EPS = 1e-8
_QMAX_INT4 = 7
_FP8_E4M3_MAX = 448.0


def _validate_group_size(group_size: int) -> int:
    if (
        isinstance(group_size, bool)
        or not isinstance(group_size, int)
        or group_size <= 0
    ):
        raise ValueError(
            f"group_size must be a positive int, got {group_size!r}"
        )
    return int(group_size)


def _validate_alpha(alpha: float) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ValueError(f"alpha must be a number, got {alpha!r}")
    alpha = float(alpha)
    if not math.isfinite(alpha) or alpha < 0.0:
        raise ValueError(f"alpha must be finite and >= 0, got {alpha!r}")
    return alpha


def _unpack_int4(packed: torch.Tensor, out_features: int, in_features: int) -> torch.Tensor:
    """Unpack two signed 4-bit values per uint8 byte into float32."""
    low = (packed & 0x0F).to(torch.int16) - 8
    high = (packed >> 4).to(torch.int16) - 8
    q = torch.stack((low, high), dim=-1).reshape(out_features, -1)
    return q[:, :in_features].to(torch.float32)


def _group_scales_and_quant(
    weight: torch.Tensor, group_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric group-wise int4 quantization of a float32 weight."""
    out_features, in_features = weight.shape
    n_groups = math.ceil(in_features / group_size)
    padded_in = n_groups * group_size
    w = weight
    if padded_in > in_features:
        w = F.pad(w, (0, padded_in - in_features))
    grouped = w.reshape(out_features, n_groups, group_size)
    absmax = grouped.abs().amax(dim=2, keepdim=True)
    scales = (absmax / _QMAX_INT4).clamp(min=_SCALE_EPS)
    q = torch.round(grouped / scales).clamp(-_QMAX_INT4, _QMAX_INT4)
    q = q.reshape(out_features, padded_in)[:, :in_features]
    return q, scales.squeeze(2)


def _dequantize_grouped(
    q: torch.Tensor, scales: torch.Tensor, group_size: int, in_features: int
) -> torch.Tensor:
    scale_cols = scales.repeat_interleave(group_size, dim=1)[:, :in_features]
    return q * scale_cols


class AWQLinear(nn.Module):
    """Activation-aware group-wise int4 linear layer (AWQ-like)."""

    def __init__(
        self,
        linear: nn.Linear,
        act_scale: torch.Tensor | None = None,
        group_size: int = 32,
    ) -> None:
        super().__init__()
        group_size = _validate_group_size(group_size)
        weight = linear.weight.detach().float()
        out_features, in_features = weight.shape
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = group_size
        self.bits = 4
        self.qmax = _QMAX_INT4

        if act_scale is None:
            act_scale = torch.ones(in_features, dtype=torch.float32)
        act_scale = torch.as_tensor(
            act_scale, dtype=torch.float32, device=weight.device
        ).reshape(-1)
        if act_scale.numel() != in_features:
            raise ValueError(
                f"act_scale must have {in_features} elements, got {act_scale.numel()}"
            )
        act_scale = act_scale.clamp(min=_SCALE_EPS)
        self.register_buffer("act_scale", act_scale.contiguous())

        scaled_weight = weight * act_scale.unsqueeze(0)
        q, scales = _group_scales_and_quant(scaled_weight, group_size)
        self.n_groups = int(scales.shape[1])
        self.register_buffer("qweight", _pack_int4(q))
        self.register_buffer("scales", scales.contiguous())
        bias = linear.bias.detach().clone() if linear.bias is not None else None
        self.register_buffer("bias", bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype if x.is_floating_point() else torch.float32
        weight = dequantize_scaled_weight(self).to(dtype=dtype)
        act_scale = self.act_scale.to(dtype=dtype)
        x_scaled = x / act_scale
        bias = self.bias.to(dtype=dtype) if self.bias is not None else None
        return F.linear(x_scaled, weight, bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits={self.bits}, group_size={self.group_size}"
        )


def dequantize_scaled_weight(module: AWQLinear) -> torch.Tensor:
    """Reconstruct the quantized scaled weight ``Q(W * s)`` in float32."""
    q = _unpack_int4(module.qweight, module.out_features, module.in_features)
    return _dequantize_grouped(
        q, module.scales.float(), module.group_size, module.in_features
    )


def dequantize_weight(module: AWQLinear | GPTQLinear | FP8Linear) -> torch.Tensor:
    """Reconstruct the effective (out_features, in_features) float32 weight."""
    if isinstance(module, AWQLinear):
        scaled = dequantize_scaled_weight(module)
        return scaled / module.act_scale.float().unsqueeze(0)
    if isinstance(module, GPTQLinear):
        q = _unpack_int4(module.qweight, module.out_features, module.in_features)
        return _dequantize_grouped(
            q, module.scales.float(), module.group_size, module.in_features
        )
    if isinstance(module, FP8Linear):
        weight = module.weight_fp8.float()
        if module.weight_granularity == "per_tensor":
            return weight * module.weight_scale.float()
        return weight * module.weight_scale.float().unsqueeze(1)
    raise TypeError(f"unsupported module type: {type(module).__name__}")


def collect_activation_scales(
    model: nn.Module,
    batches: list[torch.Tensor],
    alpha: float = 0.5,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    """Estimate per-input-channel AWQ scales from calibration activations.

    For every ``nn.Linear`` the mean absolute activation per input channel is
    accumulated over ``batches``. The scale is ``mean_abs ** alpha``,
    normalized by its geometric mean so the average scale is 1, and clamped to
    a small positive floor.
    """
    alpha = _validate_alpha(alpha)
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    stats: dict[str, dict[str, torch.Tensor | int]] = {}
    handles = []

    def make_hook(name: str, in_features: int):
        def hook(module, inputs, output):
            x = inputs[0].detach().float()
            x = x.reshape(-1, in_features)
            entry = stats[name]
            entry["sum_abs"] = entry["sum_abs"] + x.abs().sum(dim=0)
            entry["count"] = int(entry["count"]) + int(x.shape[0])
        return hook

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            stats[name] = {
                "sum_abs": torch.zeros(
                    module.in_features, dtype=torch.float32, device=device
                ),
                "count": 0,
            }
            handles.append(
                module.register_forward_hook(make_hook(name, module.in_features))
            )

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for batch in batches:
                model(batch.to(device))
    finally:
        for handle in handles:
            handle.remove()
        if was_training:
            model.train()

    scales: dict[str, torch.Tensor] = {}
    for name, entry in stats.items():
        count = max(1, int(entry["count"]))
        mean_abs = entry["sum_abs"] / count
        scale = mean_abs.clamp(min=_SCALE_EPS).pow(alpha)
        log_mean = torch.log(scale).mean()
        scale = scale / torch.exp(log_mean)
        scales[name] = scale.clamp(min=_SCALE_EPS).detach().cpu()
    return scales


def quantize_awq(
    model: nn.Module,
    calibration_batches: list[torch.Tensor],
    group_size: int = 32,
    alpha: float = 0.5,
    device: torch.device | str | None = None,
) -> nn.Module:
    """Replace every ``nn.Linear`` in ``model`` with an ``AWQLinear`` in place."""
    group_size = _validate_group_size(group_size)
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    scales = collect_activation_scales(
        model, calibration_batches, alpha=alpha, device=device
    )
    replacements: list[tuple[nn.Module, str, nn.Linear, str]] = []
    for name, module in model.named_modules():
        for child_name, child in module.named_children():
            if isinstance(child, nn.Linear):
                full_name = f"{name}.{child_name}" if name else child_name
                replacements.append((module, child_name, child, full_name))
    memo: dict[int, AWQLinear] = {}
    for parent, child_name, child, full_name in replacements:
        key = id(child)
        if key not in memo:
            memo[key] = AWQLinear(
                child, act_scale=scales.get(full_name), group_size=group_size
            )
        setattr(parent, child_name, memo[key])
    return model


def gptq_quantize_weight(
    weight: torch.Tensor,
    hessian: torch.Tensor | None = None,
    group_size: int = 32,
    damp: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPTQ-style group-wise int4 quantization with Hessian error compensation.

    ``weight`` has shape ``(out_features, in_features)`` and ``hessian`` has
    shape ``(in_features, in_features)`` (or ``None`` for plain RTN). A scale
    is fixed at the start of each group; columns are then quantized in order
    and each column's error is propagated to the remaining columns using the
    upper-triangular Cholesky factor of the inverse damped Hessian. Returns
    integer codes in ``[-7, 7]`` and per-group scales of shape
    ``(out_features, n_groups)``.
    """
    group_size = _validate_group_size(group_size)
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D, got shape {tuple(weight.shape)}")
    out_features, in_features = weight.shape
    n_groups = math.ceil(in_features / group_size)
    padded_in = n_groups * group_size
    w = weight.detach().float().clone()
    if padded_in > in_features:
        w = F.pad(w, (0, padded_in - in_features))

    h_inv = None
    if hessian is not None:
        h = hessian.detach().float()
        if h.shape != (in_features, in_features):
            raise ValueError(
                f"hessian must have shape ({in_features}, {in_features}), "
                f"got {tuple(h.shape)}"
            )
        if padded_in > in_features:
            h_padded = torch.eye(padded_in, dtype=torch.float32, device=h.device)
            h_padded[:in_features, :in_features] = h
            h = h_padded
        h = 0.5 * (h + h.T)
        diag_mean = torch.diagonal(h).mean().clamp(min=_SCALE_EPS)
        eye = torch.eye(padded_in, dtype=torch.float32, device=h.device)
        for attempt in range(5):
            damped = h + (damp * (10.0**attempt)) * diag_mean * eye
            try:
                chol = torch.linalg.cholesky(damped)
                h_inv = torch.cholesky_inverse(chol)
                h_inv = torch.linalg.cholesky(h_inv, upper=True)
                break
            except RuntimeError:
                h_inv = None

    q_all = torch.zeros_like(w)
    scales = torch.zeros(
        out_features, n_groups, dtype=torch.float32, device=w.device
    )
    for group in range(n_groups):
        start = group * group_size
        end = start + group_size
        block = w[:, start:end]
        absmax = block.abs().amax(dim=1, keepdim=True)
        scale = (absmax / _QMAX_INT4).clamp(min=_SCALE_EPS)
        scales[:, group] = scale.squeeze(1)
        if h_inv is None:
            q = torch.round(block / scale).clamp(-_QMAX_INT4, _QMAX_INT4)
            q_all[:, start:end] = q
            continue
        scale_vec = scale.squeeze(1)
        for column in range(start, end):
            wi = w[:, column]
            qi = torch.round(wi / scale_vec).clamp(-_QMAX_INT4, _QMAX_INT4)
            q_all[:, column] = qi
            if column + 1 < padded_in:
                err = wi - qi * scale_vec
                diag = h_inv[column, column].clamp(min=_SCALE_EPS)
                ratio = h_inv[column, column + 1 :] / diag
                w[:, column + 1 :] -= err.unsqueeze(1) * ratio.unsqueeze(0)

    return q_all[:, :in_features], scales


class GPTQLinear(nn.Module):
    """Error-compensated group-wise int4 linear layer (GPTQ-like)."""

    def __init__(
        self,
        linear: nn.Linear,
        hessian: torch.Tensor | None = None,
        group_size: int = 32,
        damp: float = 0.01,
    ) -> None:
        super().__init__()
        group_size = _validate_group_size(group_size)
        weight = linear.weight.detach().float()
        out_features, in_features = weight.shape
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = group_size
        self.damp = float(damp)
        self.bits = 4
        self.qmax = _QMAX_INT4
        q, scales = gptq_quantize_weight(
            weight, hessian=hessian, group_size=group_size, damp=damp
        )
        self.n_groups = int(scales.shape[1])
        self.register_buffer("qweight", _pack_int4(q))
        self.register_buffer("scales", scales.contiguous())
        bias = linear.bias.detach().clone() if linear.bias is not None else None
        self.register_buffer("bias", bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype if x.is_floating_point() else torch.float32
        weight = dequantize_weight(self).to(dtype=dtype)
        bias = self.bias.to(dtype=dtype) if self.bias is not None else None
        return F.linear(x, weight, bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits={self.bits}, group_size={self.group_size}, damp={self.damp}"
        )


def _capture_layer_hessian(
    model: nn.Module,
    layer: nn.Linear,
    batches: list[torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """Accumulate ``2 X^T X / N`` for the inputs seen by ``layer``."""
    in_features = layer.in_features
    h_sum = torch.zeros(
        in_features, in_features, dtype=torch.float32, device=device
    )
    count = 0

    def hook(module, inputs, output):
        nonlocal count
        x = inputs[0].detach().float().reshape(-1, in_features)
        h_sum.add_(x.T @ x)
        count += int(x.shape[0])

    handle = layer.register_forward_hook(hook)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for batch in batches:
                model(batch.to(device))
    finally:
        handle.remove()
        if was_training:
            model.train()
    if count == 0:
        return torch.eye(in_features, dtype=torch.float32, device=device)
    return (2.0 / count) * h_sum


def quantize_gptq(
    model: nn.Module,
    calibration_batches: list[torch.Tensor],
    group_size: int = 32,
    damp: float = 0.01,
    device: torch.device | str | None = None,
) -> nn.Module:
    """Sequentially replace every ``nn.Linear`` with a ``GPTQLinear``.

    Layers are processed in module order. Before each layer is quantized, the
    calibration batches are run through the model (with earlier layers already
    quantized) to accumulate that layer's input Hessian.
    """
    group_size = _validate_group_size(group_size)
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    replacements: list[tuple[nn.Module, str, nn.Linear]] = []
    for module in model.modules():
        for child_name, child in module.named_children():
            if isinstance(child, nn.Linear):
                replacements.append((module, child_name, child))
    memo: dict[int, GPTQLinear] = {}
    for parent, child_name, child in replacements:
        key = id(child)
        if key in memo:
            setattr(parent, child_name, memo[key])
            continue
        hessian = _capture_layer_hessian(
            model, child, calibration_batches, device
        )
        quantized = GPTQLinear(
            child, hessian=hessian, group_size=group_size, damp=damp
        )
        memo[key] = quantized
        setattr(parent, child_name, quantized)
    return model


def fp8_available() -> bool:
    """Return True when PyTorch exposes the float8 e4m3fn dtype."""
    return hasattr(torch, "float8_e4m3fn")


def _e4m3fn_positive_table() -> torch.Tensor:
    """All 127 non-negative finite float8 e4m3fn values in ascending order."""
    values = [0.0]
    for mantissa in range(1, 8):
        values.append(mantissa * (2.0**-9))
    for exponent in range(1, 16):
        for mantissa in range(8):
            if exponent == 15 and mantissa == 7:
                continue
            values.append((1.0 + mantissa / 8.0) * (2.0 ** (exponent - 7)))
    return torch.tensor(sorted(values), dtype=torch.float32)


_FP8_POSITIVE_TABLE = _e4m3fn_positive_table()
_FP8_MIDPOINTS = (_FP8_POSITIVE_TABLE[:-1] + _FP8_POSITIVE_TABLE[1:]) / 2.0


def simulate_fp8_e4m3(x: torch.Tensor) -> torch.Tensor:
    """Round ``x`` to the nearest float8 e4m3fn value without using fp8 dtypes."""
    x = x.float()
    table = _FP8_POSITIVE_TABLE.to(device=x.device)
    midpoints = _FP8_MIDPOINTS.to(device=x.device)
    sign = torch.sign(x)
    abs_x = x.abs().clamp(max=_FP8_E4M3_MAX)
    indices = torch.bucketize(abs_x.contiguous(), midpoints)
    rounded = table[indices] * sign
    return torch.where(torch.isfinite(x), rounded, x)


def _round_to_fp8(x: torch.Tensor) -> torch.Tensor:
    """Cast to float8 e4m3fn and back to float32 (or simulate if unavailable)."""
    x = x.float().clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    if fp8_available():
        return x.to(torch.float8_e4m3fn).float()
    return simulate_fp8_e4m3(x)


def fp8_roundtrip(x: torch.Tensor, scale: torch.Tensor | float) -> torch.Tensor:
    """Quantize ``x`` to float8 e4m3fn with ``scale`` and dequantize to float32."""
    scale = torch.as_tensor(scale, dtype=torch.float32, device=x.device).clamp(
        min=_SCALE_EPS
    )
    return _round_to_fp8(x.float() / scale) * scale


class FP8Linear(nn.Module):
    """Float8 e4m3fn simulated linear layer with per-tensor/per-channel scales."""

    def __init__(
        self,
        linear: nn.Linear,
        weight_granularity: str = "per_tensor",
        activation_granularity: str = "per_tensor",
        act_scale: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if weight_granularity not in ("per_tensor", "per_channel"):
            raise ValueError(
                "weight_granularity must be 'per_tensor' or 'per_channel', "
                f"got {weight_granularity!r}"
            )
        if activation_granularity not in ("per_tensor", "per_channel"):
            raise ValueError(
                "activation_granularity must be 'per_tensor' or 'per_channel', "
                f"got {activation_granularity!r}"
            )
        weight = linear.weight.detach().float()
        out_features, in_features = weight.shape
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight_granularity = weight_granularity
        self.activation_granularity = activation_granularity
        self.bits = 8

        if weight_granularity == "per_tensor":
            weight_scale = (
                weight.abs().amax() / _FP8_E4M3_MAX
            ).clamp(min=_SCALE_EPS).reshape(1)
        else:
            weight_scale = (
                weight.abs().amax(dim=1) / _FP8_E4M3_MAX
            ).clamp(min=_SCALE_EPS)
        weight_scale = weight_scale.float().contiguous()
        if weight_granularity == "per_tensor":
            quantized = _round_to_fp8(weight / weight_scale)
        else:
            quantized = _round_to_fp8(weight / weight_scale.unsqueeze(1))
        if fp8_available():
            quantized = quantized.to(torch.float8_e4m3fn)
        self.register_buffer("weight_fp8", quantized.contiguous())
        self.register_buffer("weight_scale", weight_scale)

        if activation_granularity == "per_channel":
            if act_scale is None:
                act_scale = torch.ones(in_features, dtype=torch.float32)
            act_scale = torch.as_tensor(
                act_scale, dtype=torch.float32, device=weight.device
            ).reshape(-1)
            if act_scale.numel() != in_features:
                raise ValueError(
                    f"act_scale must have {in_features} elements, "
                    f"got {act_scale.numel()}"
                )
            self.register_buffer(
                "act_scale", act_scale.clamp(min=_SCALE_EPS).contiguous()
            )
        else:
            self.register_buffer("act_scale", None)
        bias = linear.bias.detach().clone() if linear.bias is not None else None
        self.register_buffer("bias", bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype if x.is_floating_point() else torch.float32
        weight = dequantize_weight(self).to(dtype=dtype)
        if self.activation_granularity == "per_tensor":
            x_scale = (
                x.detach().float().abs().amax() / _FP8_E4M3_MAX
            ).clamp(min=_SCALE_EPS)
            x_q = fp8_roundtrip(x.float(), x_scale).to(dtype=dtype)
        else:
            x_q = fp8_roundtrip(x.float(), self.act_scale).to(dtype=dtype)
        bias = self.bias.to(dtype=dtype) if self.bias is not None else None
        return F.linear(x_q, weight, bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"weight_granularity={self.weight_granularity}, "
            f"activation_granularity={self.activation_granularity}"
        )


def collect_activation_absmax(
    model: nn.Module,
    batches: list[torch.Tensor],
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    """Per-input-channel maximum absolute activation for static FP8 scaling."""
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    stats: dict[str, torch.Tensor] = {}
    handles = []

    def make_hook(name: str, in_features: int):
        def hook(module, inputs, output):
            x = inputs[0].detach().float().reshape(-1, in_features)
            absmax = x.abs().amax(dim=0)
            if name in stats:
                stats[name] = torch.maximum(stats[name], absmax)
            else:
                stats[name] = absmax
        return hook

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            handles.append(
                module.register_forward_hook(make_hook(name, module.in_features))
            )
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for batch in batches:
                model(batch.to(device))
    finally:
        for handle in handles:
            handle.remove()
        if was_training:
            model.train()
    return {
        name: (value / _FP8_E4M3_MAX).clamp(min=_SCALE_EPS).detach().cpu()
        for name, value in stats.items()
    }


def quantize_fp8_model(
    model: nn.Module,
    weight_granularity: str = "per_tensor",
    activation_granularity: str = "per_tensor",
    calibration_batches: list[torch.Tensor] | None = None,
    device: torch.device | str | None = None,
) -> nn.Module:
    """Replace every ``nn.Linear`` in ``model`` with an ``FP8Linear``."""
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    act_scales: dict[str, torch.Tensor] = {}
    if activation_granularity == "per_channel":
        if calibration_batches is None:
            raise ValueError(
                "calibration_batches are required for per-channel activations"
            )
        act_scales = collect_activation_absmax(
            model, calibration_batches, device=device
        )
    replacements: list[tuple[nn.Module, str, nn.Linear, str]] = []
    for name, module in model.named_modules():
        for child_name, child in module.named_children():
            if isinstance(child, nn.Linear):
                full_name = f"{name}.{child_name}" if name else child_name
                replacements.append((module, child_name, child, full_name))
    memo: dict[int, FP8Linear] = {}
    for parent, child_name, child, full_name in replacements:
        key = id(child)
        if key not in memo:
            memo[key] = FP8Linear(
                child,
                weight_granularity=weight_granularity,
                activation_granularity=activation_granularity,
                act_scale=act_scales.get(full_name),
            )
        setattr(parent, child_name, memo[key])
    return model


def make_calibration_batches(
    train_path,
    block_size: int,
    n_batches: int = 8,
    batch_size: int = 4,
    device: torch.device | str = "cpu",
    seed: int = 1337,
) -> list[torch.Tensor]:
    """Draw deterministic calibration windows from a ``train.bin`` token file."""
    if n_batches < 1:
        raise ValueError(f"n_batches must be >= 1, got {n_batches}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    dataset = BinaryDataset(train_path, block_size, device=device)
    generator = torch.Generator().manual_seed(seed)
    batches: list[torch.Tensor] = []
    for _ in range(n_batches):
        x, _ = dataset.get_batch(batch_size, generator=generator)
        batches.append(x)
    return batches


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _time_call(fn, device: torch.device, warmup: int = 1, iters: int = 2):
    for _ in range(warmup):
        fn()
    _sync(device)
    start = time.perf_counter()
    out = None
    for _ in range(iters):
        out = fn()
    _sync(device)
    elapsed = time.perf_counter() - start
    return elapsed / max(1, iters), out


@torch.no_grad()
def _val_loss(
    model,
    val_path: Path,
    block_size: int,
    batch_size: int,
    eval_batches: int,
    device: torch.device,
    seed: int,
) -> float:
    model.eval()
    dataset = BinaryDataset(val_path, block_size, device=device)
    generator = torch.Generator().manual_seed(seed)
    total = 0.0
    for _ in range(eval_batches):
        x, y = dataset.get_batch(batch_size, generator=generator)
        _, loss = model(x, y)
        total += float(loss.item())
    return total / eval_batches


def _prompt_ids(data_dir: Path, length: int, offset: int = 0) -> torch.Tensor:
    val_path = data_dir / "val.bin"
    if not val_path.exists():
        raise FileNotFoundError(
            f"{val_path} not found; run the Phase 2 pipeline first"
        )
    tokens = np.memmap(val_path, dtype=np.uint16, mode="r")
    if len(tokens) < offset + length:
        raise ValueError(
            f"val.bin has {len(tokens)} tokens, need at least {offset + length}"
        )
    return torch.tensor(
        np.asarray(tokens[offset : offset + length], dtype=np.int64)
    ).unsqueeze(0)


def run_quant_advanced(
    base_checkpoint="checkpoints/phase2/clean/best.pt",
    data_dir="data/phase2/clean",
    results_path="reports/phase9_quant_advanced_results.json",
    eval_batches: int = 50,
    batch_size: int = 32,
    calib_batches: int = 8,
    calib_batch_size: int = 4,
    group_size: int = 32,
    awq_alpha: float = 0.5,
    gptq_damp: float = 0.01,
    prompt_tokens: int = 16,
    gen_tokens: int = 32,
    seed: int = 1337,
    device: str = "auto",
) -> dict:
    """Benchmark AWQ, GPTQ, and FP8 quantization against fp32 and int4 RTN."""
    if eval_batches < 1:
        raise ValueError(f"eval_batches must be >= 1, got {eval_batches}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if gen_tokens < 1:
        raise ValueError(f"gen_tokens must be >= 1, got {gen_tokens}")
    group_size = _validate_group_size(group_size)
    awq_alpha = _validate_alpha(awq_alpha)

    data_path = Path(data_dir)
    train_path = data_path / "train.bin"
    val_path = data_path / "val.bin"
    if not train_path.exists():
        raise FileNotFoundError(
            f"{train_path} not found; run the Phase 2 pipeline first"
        )
    if not val_path.exists():
        raise FileNotFoundError(
            f"{val_path} not found; run the Phase 2 pipeline first"
        )

    device_obj = resolve_device(device)
    set_seed(seed)
    base_model, _ = load_model(base_checkpoint, device_obj)
    base_model = base_model.float().eval()
    block_size = base_model.cfg.block_size

    calibration_batches = make_calibration_batches(
        train_path,
        block_size,
        n_batches=calib_batches,
        batch_size=calib_batch_size,
        device=device_obj,
        seed=seed,
    )
    prompt = _prompt_ids(data_path, prompt_tokens).to(device_obj)

    specs = [
        ("fp32", 32, lambda m: m),
        (
            "int4_rtn",
            4,
            lambda m: quantize_model(m, bits=4, group_size=group_size),
        ),
        (
            "awq_int4",
            4,
            lambda m: quantize_awq(
                m,
                calibration_batches,
                group_size=group_size,
                alpha=awq_alpha,
                device=device_obj,
            ),
        ),
        (
            "gptq_int4",
            4,
            lambda m: quantize_gptq(
                m,
                calibration_batches,
                group_size=group_size,
                damp=gptq_damp,
                device=device_obj,
            ),
        ),
        (
            "fp8_per_tensor",
            8,
            lambda m: quantize_fp8_model(
                m,
                weight_granularity="per_tensor",
                activation_granularity="per_tensor",
                device=device_obj,
            ),
        ),
        (
            "fp8_per_channel",
            8,
            lambda m: quantize_fp8_model(
                m,
                weight_granularity="per_channel",
                activation_granularity="per_channel",
                calibration_batches=calibration_batches,
                device=device_obj,
            ),
        ),
    ]

    variants: list[dict] = []
    for name, bits, transform in specs:
        model = copy.deepcopy(base_model).to(device_obj)
        t0 = time.perf_counter()
        model = transform(model)
        quantize_s = time.perf_counter() - t0 if name != "fp32" else 0.0
        model.eval()
        memory_bytes = int(model_memory_bytes(model))
        val_loss = _val_loss(
            model,
            val_path,
            block_size,
            batch_size,
            eval_batches,
            device_obj,
            seed + 1,
        )
        with torch.no_grad():
            gen_s, _ = _time_call(
                lambda: generate_cached(
                    model, prompt, gen_tokens, temperature=0.0
                ),
                device_obj,
                warmup=1,
                iters=2,
            )
        variants.append(
            {
                "name": name,
                "bits": int(bits),
                "memory_bytes": memory_bytes,
                "memory_mb": memory_bytes / 1e6,
                "val_loss": float(val_loss),
                "val_perplexity": float(math.exp(val_loss)),
                "delta_val_loss": 0.0,
                "tokens_per_sec": float(gen_tokens / gen_s) if gen_s > 0 else 0.0,
                "quantize_s": float(quantize_s),
            }
        )

    fp32 = next(v for v in variants if v["name"] == "fp32")
    for variant in variants:
        variant["delta_val_loss"] = float(
            variant["val_loss"] - fp32["val_loss"]
        )
        variant["memory_reduction_vs_fp32"] = (
            float(fp32["memory_bytes"] / variant["memory_bytes"])
            if variant["memory_bytes"] > 0
            else 0.0
        )
    by_name = {v["name"]: v for v in variants}

    summary = {
        "fp32_val_loss": fp32["val_loss"],
        "fp32_memory_mb": fp32["memory_mb"],
        "fp32_tokens_per_sec": fp32["tokens_per_sec"],
    }
    for name in (
        "int4_rtn",
        "awq_int4",
        "gptq_int4",
        "fp8_per_tensor",
        "fp8_per_channel",
    ):
        variant = by_name[name]
        summary[f"{name}_val_loss"] = variant["val_loss"]
        summary[f"{name}_delta_val_loss"] = variant["delta_val_loss"]
        summary[f"{name}_memory_mb"] = variant["memory_mb"]
        summary[f"{name}_memory_reduction"] = variant["memory_reduction_vs_fp32"]
        summary[f"{name}_tokens_per_sec"] = variant["tokens_per_sec"]
        summary[f"{name}_quantize_s"] = variant["quantize_s"]

    verdict = (
        f"AWQ int4 val loss {by_name['awq_int4']['val_loss']:.4f} "
        f"({by_name['awq_int4']['delta_val_loss']:+.4f}) at "
        f"{by_name['awq_int4']['memory_reduction_vs_fp32']:.2f}x memory; "
        f"GPTQ int4 {by_name['gptq_int4']['val_loss']:.4f} "
        f"({by_name['gptq_int4']['delta_val_loss']:+.4f}) at "
        f"{by_name['gptq_int4']['memory_reduction_vs_fp32']:.2f}x; "
        f"FP8 per-tensor {by_name['fp8_per_tensor']['val_loss']:.4f} "
        f"({by_name['fp8_per_tensor']['delta_val_loss']:+.4f}) at "
        f"{by_name['fp8_per_tensor']['memory_reduction_vs_fp32']:.2f}x."
    )

    results = {
        "verdict": verdict,
        "summary": summary,
        "config": {
            "base_checkpoint": str(base_checkpoint),
            "data_dir": str(data_dir),
            "eval_batches": int(eval_batches),
            "batch_size": int(batch_size),
            "val_tokens": int(eval_batches * batch_size * block_size),
            "block_size": int(block_size),
            "calib_batches": int(calib_batches),
            "calib_batch_size": int(calib_batch_size),
            "calib_tokens": int(calib_batches * calib_batch_size * block_size),
            "group_size": int(group_size),
            "awq_alpha": float(awq_alpha),
            "gptq_damp": float(gptq_damp),
            "prompt_tokens": int(prompt_tokens),
            "gen_tokens": int(gen_tokens),
            "seed": int(seed),
            "device": str(device_obj),
            "fp8_native": bool(fp8_available()),
        },
        "variants": variants,
        "comparisons": {
            "awq_vs_rtn_val_loss_delta": float(
                by_name["awq_int4"]["val_loss"]
                - by_name["int4_rtn"]["val_loss"]
            ),
            "gptq_vs_rtn_val_loss_delta": float(
                by_name["gptq_int4"]["val_loss"]
                - by_name["int4_rtn"]["val_loss"]
            ),
            "fp8_per_channel_vs_per_tensor_val_loss_delta": float(
                by_name["fp8_per_channel"]["val_loss"]
                - by_name["fp8_per_tensor"]["val_loss"]
            ),
            "best_int4_by_val_loss": min(
                ("int4_rtn", "awq_int4", "gptq_int4"),
                key=lambda name: by_name[name]["val_loss"],
            ),
        },
    }

    results_file = Path(results_path)
    results_file.parent.mkdir(parents=True, exist_ok=True)
    results_file.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("Phase 9 advanced quantization summary")
    print(
        f"{'variant':<18}{'mem MB':>9}{'x fp32':>8}"
        f"{'val loss':>11}{'delta':>10}{'tok/s':>10}{'quant s':>9}"
    )
    for variant in variants:
        print(
            f"{variant['name']:<18}{variant['memory_mb']:>9.3f}"
            f"{variant['memory_reduction_vs_fp32']:>8.2f}"
            f"{variant['val_loss']:>11.4f}"
            f"{variant['delta_val_loss']:>+10.4f}"
            f"{variant['tokens_per_sec']:>10.1f}"
            f"{variant['quantize_s']:>9.2f}"
        )
    print(f"results: {results_file}")
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark AWQ, GPTQ, and FP8 quantization on tiny-llm."
    )
    parser.add_argument(
        "--base-checkpoint", default="checkpoints/phase2/clean/best.pt"
    )
    parser.add_argument("--data-dir", default="data/phase2/clean")
    parser.add_argument(
        "--results", default="reports/phase9_quant_advanced_results.json"
    )
    parser.add_argument("--eval-batches", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--calib-batches", type=int, default=8)
    parser.add_argument("--calib-batch-size", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--awq-alpha", type=float, default=0.5)
    parser.add_argument("--gptq-damp", type=float, default=0.01)
    parser.add_argument("--prompt-tokens", type=int, default=16)
    parser.add_argument("--gen-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="auto")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_quant_advanced(
            base_checkpoint=args.base_checkpoint,
            data_dir=args.data_dir,
            results_path=args.results,
            eval_batches=args.eval_batches,
            batch_size=args.batch_size,
            calib_batches=args.calib_batches,
            calib_batch_size=args.calib_batch_size,
            group_size=args.group_size,
            awq_alpha=args.awq_alpha,
            gptq_damp=args.gptq_damp,
            prompt_tokens=args.prompt_tokens,
            gen_tokens=args.gen_tokens,
            seed=args.seed,
            device=args.device,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
