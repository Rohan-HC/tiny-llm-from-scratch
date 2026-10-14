"""Memory-mapped binary token dataset for language-model training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class BinaryDataset:
    """A uint16 token stream stored on disk, memory-mapped for random access.

    ``get_batch`` samples ``batch_size`` random contiguous windows of
    ``block_size + 1`` tokens and returns ``(x, y)`` where ``y`` is ``x``
    shifted one token to the right.
    """

    def __init__(self, path, block_size: int, device="cpu"):
        self.path = Path(path)
        self.block_size = int(block_size)
        if self.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {self.block_size}")
        self.device = torch.device(device)
        if not self.path.exists():
            raise FileNotFoundError(f"token file not found: {self.path}")
        n_tokens = self.path.stat().st_size // np.dtype(np.uint16).itemsize
        if n_tokens < self.block_size + 1:
            raise ValueError(
                f"{self.path} contains {n_tokens} tokens, but at least "
                f"{self.block_size + 1} (block_size + 1) are required"
            )
        self.data = np.memmap(self.path, dtype=np.uint16, mode="r")

    def __len__(self) -> int:
        return len(self.data)

    def get_batch(
        self, batch_size: int, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        starts = torch.randint(
            0,
            len(self.data) - self.block_size - 1,
            (batch_size,),
            generator=generator,
        )
        offsets = np.arange(self.block_size + 1, dtype=np.int64)
        idx = starts.numpy().astype(np.int64)[:, None] + offsets[None, :]
        windows = np.asarray(self.data[idx], dtype=np.int64)
        x = torch.from_numpy(windows[:, :-1].copy()).to(self.device)
        y = torch.from_numpy(windows[:, 1:].copy()).to(self.device)
        return x, y
