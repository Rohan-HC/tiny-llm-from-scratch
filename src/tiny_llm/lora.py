"""LoRA (Low-Rank Adaptation) utilities for tiny-llm."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """A frozen ``nn.Linear`` plus a trainable low-rank update.

    The forward pass is ``base(x) + dropout(x) @ A.T @ B.T * scaling`` where
    ``A`` has shape ``(r, in_features)`` and ``B`` has shape
    ``(out_features, r)``. ``B`` is initialized to zero so the wrapped module
    starts out identical to ``base``.
    """

    def __init__(
        self,
        base: nn.Linear,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"r must be positive, got {r}")
        self.base = base
        for param in self.base.parameters():
            param.requires_grad = False
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.r
        self.A = nn.Parameter(
            torch.empty(
                self.r,
                base.in_features,
                device=base.weight.device,
                dtype=base.weight.dtype,
            )
        )
        self.B = nn.Parameter(
            torch.zeros(
                base.out_features,
                self.r,
                device=base.weight.device,
                dtype=base.weight.dtype,
            )
        )
        nn.init.normal_(self.A, mean=0.0, std=0.02)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (self.dropout(x) @ self.A.T @ self.B.T) * self.scaling

    def merge(self) -> nn.Linear:
        """Return a new ``nn.Linear`` with the LoRA update folded into its weight."""
        with torch.no_grad():
            weight = self.base.weight + (self.B @ self.A) * self.scaling
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        merged.weight = nn.Parameter(
            weight.detach().clone(),
            requires_grad=self.base.weight.requires_grad,
        )
        if self.base.bias is not None:
            merged.bias = nn.Parameter(
                self.base.bias.detach().clone(),
                requires_grad=self.base.bias.requires_grad,
            )
        merged.train(self.base.training)
        return merged


def apply_lora(
    model: nn.Module,
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    target_modules: tuple[str, ...] = ("qkv", "proj", "fc"),
) -> nn.Module:
    """Wrap matching ``nn.Linear`` leaf modules in ``LoRALinear`` in place.

    A linear is wrapped when its attribute name in its parent module is in
    ``target_modules``. All parameters are frozen except the LoRA ``A``/``B``
    matrices. Returns ``model``.
    """
    targets = tuple(target_modules)
    replacements: list[tuple[nn.Module, str, nn.Linear]] = []
    for module in model.modules():
        for child_name, child in module.named_children():
            if child_name in targets and isinstance(child, nn.Linear):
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


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Return the trainable parameters (the LoRA ``A``/``B`` matrices)."""
    return [param for param in model.parameters() if param.requires_grad]


def count_trainable_params(model: nn.Module) -> int:
    """Return the total number of elements in trainable parameters."""
    return sum(param.numel() for param in lora_parameters(model))


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return only the LoRA ``A``/``B`` tensors keyed by module path."""
    state: dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            prefix = f"{name}." if name else ""
            state[f"{prefix}A"] = module.A.detach()
            state[f"{prefix}B"] = module.B.detach()
    return state


def save_lora(model: nn.Module, path, config: dict) -> None:
    """Save the LoRA adapter and its config to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"lora": lora_state_dict(model), "config": config}, path)


def load_lora(model: nn.Module, path) -> dict:
    """Load a saved LoRA adapter into an already wrapped model.

    Keys must match the model's LoRA modules exactly; missing or unexpected
    keys raise ``ValueError``. Returns the saved config dict.
    """
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if (
        not isinstance(payload, dict)
        or "lora" not in payload
        or "config" not in payload
    ):
        raise ValueError(f"{path} must contain 'lora' and 'config' entries")
    state = payload["lora"]
    if not isinstance(state, dict):
        raise ValueError("'lora' entry must be a state dict")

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

    with torch.no_grad():
        for key, tensor in state.items():
            target = expected[key]
            if tuple(tensor.shape) != tuple(target.shape):
                raise ValueError(
                    f"shape mismatch for {key}: expected {tuple(target.shape)}, "
                    f"got {tuple(tensor.shape)}"
                )
            target.copy_(tensor.to(device=target.device, dtype=target.dtype))
    return payload["config"]


def merge_lora(model: nn.Module) -> nn.Module:
    """Replace every ``LoRALinear`` in ``model`` with its merged ``nn.Linear``."""
    replacements: list[tuple[nn.Module, str, LoRALinear]] = []
    for module in model.modules():
        for child_name, child in module.named_children():
            if isinstance(child, LoRALinear):
                replacements.append((module, child_name, child))
    for parent, child_name, child in replacements:
        setattr(parent, child_name, child.merge())
    return model
