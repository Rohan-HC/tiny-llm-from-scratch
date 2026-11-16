"""Weight-only symmetric quantization (int8 / packed int4) for tiny-llm."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

_SCALE_EPS = 1e-8


def _validate_bits(bits: int) -> int:
    if isinstance(bits, bool) or bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits!r}")
    return int(bits)


def _validate_group_size(group_size: int | None) -> int | None:
    if group_size is None:
        return None
    if (
        isinstance(group_size, bool)
        or not isinstance(group_size, int)
        or group_size <= 0
    ):
        raise ValueError(
            f"group_size must be a positive int or None, got {group_size!r}"
        )
    return group_size


def _pack_int4(q: torch.Tensor) -> torch.Tensor:
    """Pack signed 4-bit values in [-7, 7] two per uint8 byte.

    Low nibble holds even columns (q + 8), high nibble holds odd columns
    (q + 8). An odd trailing column is padded with q = 0 (nibble 8).
    """
    out_features, in_features = q.shape
    if in_features % 2:
        q = F.pad(q, (0, 1))
    shifted = q.to(torch.int16) + 8
    low = shifted[:, 0::2]
    high = shifted[:, 1::2]
    return (low | (high << 4)).to(torch.uint8).contiguous()


class QuantizedLinear(nn.Module):
    """Symmetric weight-only quantized linear layer (int8 or packed int4)."""

    def __init__(
        self,
        linear: nn.Linear,
        bits: int = 8,
        group_size: int | None = None,
    ) -> None:
        super().__init__()
        bits = _validate_bits(bits)
        group_size = _validate_group_size(group_size)

        weight = linear.weight.detach()
        out_features, in_features = weight.shape
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.bits = bits
        self.group_size = group_size
        self.qmax = 127 if bits == 8 else 7

        scale_dtype = (
            weight.dtype
            if weight.dtype in (torch.float16, torch.bfloat16)
            else torch.float32
        )
        w = weight.to(torch.float32)
        if group_size is None:
            n_groups = 1
            absmax = w.abs().amax(dim=1, keepdim=True)
            scales = (absmax / self.qmax).clamp(min=_SCALE_EPS).to(scale_dtype)
            q = torch.round(w / scales.to(torch.float32)).clamp(
                -self.qmax, self.qmax
            )
            scales = scales.squeeze(1)
        else:
            n_groups = math.ceil(in_features / group_size)
            padded_in = n_groups * group_size
            if padded_in > in_features:
                w = F.pad(w, (0, padded_in - in_features))
            grouped = w.reshape(out_features, n_groups, group_size)
            absmax = grouped.abs().amax(dim=2, keepdim=True)
            scales = (absmax / self.qmax).clamp(min=_SCALE_EPS).to(scale_dtype)
            q = torch.round(grouped / scales.to(torch.float32)).clamp(
                -self.qmax, self.qmax
            )
            q = q.reshape(out_features, padded_in)[:, :in_features]
            scales = scales.squeeze(2)
        self.n_groups = n_groups

        if bits == 8:
            qweight = q.to(torch.int8).contiguous()
        else:
            qweight = _pack_int4(q)

        self.register_buffer("qweight", qweight)
        self.register_buffer("scales", scales.contiguous())
        bias = linear.bias.detach().clone() if linear.bias is not None else None
        self.register_buffer("bias", bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype if x.is_floating_point() else self.scales.dtype
        weight = dequantize_weight(self).to(dtype=dtype)
        bias = self.bias.to(dtype=dtype) if self.bias is not None else None
        return F.linear(x, weight, bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits={self.bits}, group_size={self.group_size}"
        )


def dequantize_weight(module: QuantizedLinear) -> torch.Tensor:
    """Reconstruct the (out_features, in_features) float32 weight."""
    scales = module.scales.to(torch.float32)
    if module.bits == 8:
        q = module.qweight.to(torch.float32)
    else:
        packed = module.qweight
        low = (packed & 0x0F).to(torch.int16) - 8
        high = (packed >> 4).to(torch.int16) - 8
        q = torch.stack((low, high), dim=-1).reshape(module.out_features, -1)
        q = q[:, : module.in_features].to(torch.float32)

    if module.group_size is None:
        return q * scales.unsqueeze(1)
    scale_cols = scales.repeat_interleave(module.group_size, dim=1)
    scale_cols = scale_cols[:, : module.in_features]
    return q * scale_cols


def quantize_model(
    model: nn.Module,
    bits: int = 8,
    group_size: int | None = None,
) -> nn.Module:
    """Replace every nn.Linear in ``model`` with a QuantizedLinear in place."""
    bits = _validate_bits(bits)
    group_size = _validate_group_size(group_size)
    if isinstance(model, nn.Linear):
        return QuantizedLinear(model, bits=bits, group_size=group_size)

    memo: dict[int, QuantizedLinear] = {}

    def _replace(module: nn.Module) -> None:
        for name, child in list(module._modules.items()):
            if child is None:
                continue
            if isinstance(child, nn.Linear):
                key = id(child)
                if key not in memo:
                    memo[key] = QuantizedLinear(
                        child, bits=bits, group_size=group_size
                    )
                module._modules[name] = memo[key]
            else:
                _replace(child)

    _replace(model)
    return model


def model_memory_bytes(model: nn.Module) -> int:
    """Total bytes of all parameters and buffers in ``model``."""
    total = 0
    for param in model.parameters():
        total += param.numel() * param.element_size()
    for buf in model.buffers():
        total += buf.numel() * buf.element_size()
    return int(total)


def quantization_summary(model: nn.Module) -> dict:
    """Summarize quantized layers and storage bytes for ``model``."""
    quantized = [m for m in model.modules() if isinstance(m, QuantizedLinear)]
    bits = quantized[0].bits if quantized else 0
    quantized_bytes = 0
    seen: set[int] = set()
    for module in quantized:
        for tensor in (*module.parameters(), *module.buffers()):
            key = id(tensor)
            if key in seen:
                continue
            seen.add(key)
            quantized_bytes += tensor.numel() * tensor.element_size()
    return {
        "bits": int(bits),
        "linear_layers": len(quantized),
        "quantized_bytes": int(quantized_bytes),
        "total_bytes": int(model_memory_bytes(model)),
    }
