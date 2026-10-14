"""Download raw text corpora for tiny-llm."""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

URLS = {
    "tinyshakespeare": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    "tinystories": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
}


def download(name: str, out: str | Path | None = None) -> Path:
    if name not in URLS:
        raise ValueError(
            f"unknown dataset {name!r}; choose from {', '.join(sorted(URLS))}"
        )
    out_path = Path(out) if out is not None else Path("data/raw") / f"{name}.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(URLS[name], headers={"User-Agent": "tiny-llm/0.1"})
    with urllib.request.urlopen(request) as response, open(out_path, "wb") as f:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    return out_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Download a raw text corpus for tiny-llm.")
    parser.add_argument(
        "dataset",
        choices=sorted(URLS),
        help="dataset to download",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output path (default: data/raw/<dataset>.txt)",
    )
    args = parser.parse_args(argv)
    try:
        path = download(args.dataset, args.out)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    size = path.stat().st_size
    print(f"Downloaded {args.dataset} to {path} ({size:,} bytes, {size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
