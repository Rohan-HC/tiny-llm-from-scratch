"""Tokenize a raw text corpus into uint16 train/val token files."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .tokenizer import BPETokenizer


def prepare(
    input_path,
    out_dir,
    vocab_size: int = 1024,
    val_fraction: float = 0.1,
    seed: int = 1337,
) -> dict:
    """Train a BPE tokenizer on ``input_path`` and write a processed dataset.

    The token stream is split sequentially: the first ``1 - val_fraction`` of
    tokens become ``train.bin`` and the remainder ``val.bin``. ``seed`` is
    accepted for CLI/API compatibility; the sequential split is deterministic.
    """
    if vocab_size > 65536:
        raise ValueError(
            f"vocab_size must be <= 65536 to fit in uint16 token files, got {vocab_size}"
        )
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in [0, 1), got {val_fraction}")
    input_path = Path(input_path)
    out_dir = Path(out_dir)
    if not input_path.exists():
        raise FileNotFoundError(f"input text not found: {input_path}")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    text = input_path.read_text(encoding="utf-8")
    t_read = time.perf_counter()

    tokenizer = BPETokenizer.train(text, vocab_size=vocab_size)
    t_train = time.perf_counter()

    ids = tokenizer.encode(text)
    t_encode = time.perf_counter()

    n_val = int(len(ids) * val_fraction)
    if val_fraction > 0 and n_val == 0 and len(ids) > 1:
        n_val = 1
    n_train = len(ids) - n_val
    train_ids = ids[:n_train]
    val_ids = ids[n_train:]

    np.asarray(train_ids, dtype=np.uint16).tofile(out_dir / "train.bin")
    np.asarray(val_ids, dtype=np.uint16).tofile(out_dir / "val.bin")
    tokenizer.save(out_dir / "tokenizer.json")

    chars_per_token = len(text) / len(ids) if ids else 0.0
    meta = {
        "vocab_size": tokenizer.vocab_size,
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "chars": len(text),
        "chars_per_token": chars_per_token,
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    t_end = time.perf_counter()

    print(f"Prepared {input_path} -> {out_dir}")
    print(f"  chars:       {len(text):,}")
    print(
        f"  tokens:      {len(ids):,} (train {len(train_ids):,} / val {len(val_ids):,})"
    )
    print(f"  vocab_size:  {tokenizer.vocab_size}")
    print(f"  chars/token: {chars_per_token:.3f}")
    print(
        f"  time:        read {t_read - t0:.2f}s, train {t_train - t_read:.2f}s, "
        f"encode {t_encode - t_train:.2f}s, total {t_end - t0:.2f}s"
    )
    return meta


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Train a BPE tokenizer and write uint16 train/val token files."
    )
    parser.add_argument(
        "--input",
        default="data/raw/tinyshakespeare.txt",
        help="raw UTF-8 text file (default: data/raw/tinyshakespeare.txt)",
    )
    parser.add_argument(
        "--out-dir",
        default="data/processed",
        help="output directory (default: data/processed)",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=1024,
        help="target vocabulary size (default: 1024)",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.1,
        help="fraction of tokens held out for validation (default: 0.1)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="random seed (default: 1337; sequential split is deterministic)",
    )
    args = parser.parse_args(argv)
    try:
        prepare(
            args.input,
            args.out_dir,
            vocab_size=args.vocab_size,
            val_fraction=args.val_fraction,
            seed=args.seed,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
