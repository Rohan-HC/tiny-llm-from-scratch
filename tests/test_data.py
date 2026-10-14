from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tiny_llm.data import BinaryDataset
from tiny_llm.prepare import prepare
from tiny_llm.tokenizer import BPETokenizer


def _write_tokens(path: Path, tokens) -> Path:
    np.asarray(tokens, dtype=np.uint16).tofile(path)
    return path


def _tiny_corpus() -> str:
    base = (
        "First Citizen:\nBefore we proceed any further, hear me speak.\n\n"
        "All:\nSpeak, speak.\n\n"
        "Second Citizen:\nYou are all resolved rather to die than to famish?\n\n"
    )
    return base * 60


def test_binary_dataset_len_and_batch_shapes(tmp_path):
    tokens = np.arange(1000, dtype=np.uint16)
    path = _write_tokens(tmp_path / "tokens.bin", tokens)
    ds = BinaryDataset(path, block_size=16)
    assert len(ds) == 1000

    x, y = ds.get_batch(4, generator=torch.Generator().manual_seed(0))
    assert x.shape == (4, 16)
    assert y.shape == (4, 16)
    assert x.dtype == torch.int64
    assert y.dtype == torch.int64
    assert x.device.type == "cpu"
    assert y.device.type == "cpu"
    # y is x shifted by one token in the underlying stream
    assert torch.equal(y, x + 1)
    assert torch.equal(y[:, :-1], x[:, 1:])
    assert int(x.min()) >= 0
    assert int(y.max()) <= 999


def test_binary_dataset_y_is_shifted_x_on_random_stream(tmp_path):
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, 1024, size=300, dtype=np.uint16)
    path = _write_tokens(tmp_path / "tokens.bin", tokens)
    ds = BinaryDataset(path, block_size=12)
    x, y = ds.get_batch(5, generator=torch.Generator().manual_seed(42))
    assert torch.equal(y[:, :-1], x[:, 1:])
    for row in range(5):
        xs = x[row].tolist()
        ys = y[row].tolist()
        for i in range(len(tokens) - 12):
            if tokens[i : i + 12].tolist() == xs:
                assert int(tokens[i + 12]) == ys[-1]
                break
        else:
            pytest.fail("batch row not found in token stream")


def test_binary_dataset_deterministic_with_seeded_generator(tmp_path):
    tokens = np.arange(500, dtype=np.uint16)
    path = _write_tokens(tmp_path / "tokens.bin", tokens)
    ds = BinaryDataset(path, block_size=8)
    x1, y1 = ds.get_batch(3, generator=torch.Generator().manual_seed(123))
    x2, y2 = ds.get_batch(3, generator=torch.Generator().manual_seed(123))
    assert torch.equal(x1, x2)
    assert torch.equal(y1, y2)
    x3, _ = ds.get_batch(3, generator=torch.Generator().manual_seed(124))
    assert not torch.equal(x1, x3)


@pytest.mark.parametrize("n_tokens", [0, 1, 16])
def test_binary_dataset_too_short_raises(tmp_path, n_tokens):
    path = tmp_path / f"short_{n_tokens}.bin"
    _write_tokens(path, np.arange(n_tokens, dtype=np.uint16))
    with pytest.raises(ValueError):
        BinaryDataset(path, block_size=16)


def test_binary_dataset_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        BinaryDataset(tmp_path / "missing.bin", block_size=8)


def test_prepare_writes_dataset_and_roundtrips(tmp_path):
    text = _tiny_corpus()
    input_path = tmp_path / "raw.txt"
    input_path.write_text(text, encoding="utf-8")
    out_dir = tmp_path / "processed"
    meta = prepare(input_path, out_dir, vocab_size=320, val_fraction=0.1, seed=1337)

    for name in ("train.bin", "val.bin", "tokenizer.json", "meta.json"):
        assert (out_dir / name).exists()

    saved_meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert set(saved_meta) == {
        "vocab_size",
        "train_tokens",
        "val_tokens",
        "chars",
        "chars_per_token",
    }
    assert saved_meta == meta
    assert saved_meta["vocab_size"] <= 320
    assert saved_meta["chars"] == len(text)
    total = saved_meta["train_tokens"] + saved_meta["val_tokens"]
    assert total > 0
    assert saved_meta["val_tokens"] == int(total * 0.1)
    assert saved_meta["chars_per_token"] == pytest.approx(len(text) / total)

    train = np.fromfile(out_dir / "train.bin", dtype=np.uint16)
    val = np.fromfile(out_dir / "val.bin", dtype=np.uint16)
    assert len(train) == saved_meta["train_tokens"]
    assert len(val) == saved_meta["val_tokens"]
    assert int(max(train.max(), val.max())) < saved_meta["vocab_size"]

    tok = BPETokenizer.load(out_dir / "tokenizer.json")
    assert tok.vocab_size == saved_meta["vocab_size"]
    assert tok.decode(train.tolist() + val.tolist()) == text

    ds = BinaryDataset(out_dir / "train.bin", block_size=8)
    assert len(ds) == saved_meta["train_tokens"]
    x, y = ds.get_batch(2, generator=torch.Generator().manual_seed(0))
    assert x.shape == (2, 8)
    assert y.shape == (2, 8)


def test_prepare_rejects_vocab_size_over_uint16(tmp_path):
    input_path = tmp_path / "raw.txt"
    input_path.write_text("hello world " * 20, encoding="utf-8")
    with pytest.raises(ValueError, match="65536"):
        prepare(input_path, tmp_path / "out", vocab_size=65537)


def test_prepare_cli(tmp_path):
    text = _tiny_corpus()
    input_path = tmp_path / "raw.txt"
    input_path.write_text(text, encoding="utf-8")
    out_dir = tmp_path / "processed"
    env = os.environ.copy()
    src = Path(__file__).resolve().parents[1] / "src"
    env["PYTHONPATH"] = str(src) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tiny_llm.prepare",
            "--input",
            str(input_path),
            "--out-dir",
            str(out_dir),
            "--vocab-size",
            "300",
            "--val-fraction",
            "0.1",
            "--seed",
            "7",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert (out_dir / "train.bin").exists()
    assert (out_dir / "val.bin").exists()
    assert (out_dir / "tokenizer.json").exists()
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["vocab_size"] <= 300
    assert "Prepared" in result.stdout


def test_download_urls_and_unknown_dataset(tmp_path):
    from tiny_llm.download import URLS, download

    assert set(URLS) == {"tinyshakespeare", "tinystories"}
    assert URLS["tinyshakespeare"].startswith("https://")
    assert URLS["tinystories"].startswith("https://")
    with pytest.raises(ValueError):
        download("not-a-dataset", out=tmp_path / "x.txt")
