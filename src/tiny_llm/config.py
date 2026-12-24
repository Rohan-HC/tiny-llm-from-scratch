"""Configuration dataclasses and TOML loading for tiny-llm."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    vocab_size: int = 1024
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.0
    tie_weights: bool = True
    pos_encoding: str = "learned"
    rope_theta: float = 10000.0
    sliding_window: int | None = None

    def __post_init__(self) -> None:
        if self.pos_encoding not in ("learned", "rope"):
            raise ValueError(
                f"pos_encoding must be 'learned' or 'rope', got {self.pos_encoding!r}"
            )
        if isinstance(self.rope_theta, bool) or not isinstance(
            self.rope_theta, (int, float)
        ):
            raise ValueError(
                f"rope_theta must be a positive number, got {self.rope_theta!r}"
            )
        if self.rope_theta <= 0:
            raise ValueError(
                f"rope_theta must be positive, got {self.rope_theta}"
            )
        if self.sliding_window is not None:
            if isinstance(self.sliding_window, bool) or not isinstance(
                self.sliding_window, int
            ):
                raise ValueError(
                    "sliding_window must be an int or None, got "
                    f"{self.sliding_window!r}"
                )
            if self.sliding_window < 1:
                raise ValueError(
                    f"sliding_window must be >= 1, got {self.sliding_window}"
                )


@dataclass
class TrainConfig:
    data_dir: str = "data/processed"
    out_dir: str = "checkpoints"
    batch_size: int = 32
    grad_accum_steps: int = 1
    max_steps: int = 500
    eval_interval: int = 100
    eval_iters: int = 20
    learning_rate: float = 3e-3
    min_lr: float = 3e-4
    warmup_steps: int = 50
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    seed: int = 1337
    device: str = "auto"
    dtype: str = "auto"
    log_interval: int = 10


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _build_section(table: Any, cls: type, table_name: str) -> Any:
    if not isinstance(table, dict):
        raise ValueError(f"[{table_name}] must be a TOML table")

    valid_fields = {f.name: f for f in fields(cls)}
    unknown = sorted(set(table) - set(valid_fields))
    if unknown:
        raise ValueError(
            f"Unknown key(s) in [{table_name}]: {', '.join(unknown)}"
        )

    kwargs: dict[str, Any] = {}
    for name, value in table.items():
        default = valid_fields[name].default
        if isinstance(default, bool):
            if not isinstance(value, bool):
                raise ValueError(
                    f"[{table_name}].{name} must be a bool, got {type(value).__name__}"
                )
        elif isinstance(default, float):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"[{table_name}].{name} must be a number, got {type(value).__name__}"
                )
            value = float(value)
        elif isinstance(default, int):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(
                    f"[{table_name}].{name} must be an int, got {type(value).__name__}"
                )
        elif isinstance(default, str):
            if not isinstance(value, str):
                raise ValueError(
                    f"[{table_name}].{name} must be a string, got {type(value).__name__}"
                )
        kwargs[name] = value

    return cls(**kwargs)


def load_config(path: str | Path) -> Config:
    """Load a Config from a TOML file.

    The file may contain ``[model]`` and ``[train]`` tables; missing tables or
    keys fall back to the dataclass defaults. Unknown keys raise ValueError.
    """
    with Path(path).open("rb") as f:
        data = tomllib.load(f)

    unknown_top = sorted(set(data) - {"model", "train"})
    if unknown_top:
        raise ValueError(
            f"Unknown top-level key(s) in config: {', '.join(unknown_top)}"
        )

    model = _build_section(data.get("model", {}), ModelConfig, "model")
    train = _build_section(data.get("train", {}), TrainConfig, "train")
    return Config(model=model, train=train)
