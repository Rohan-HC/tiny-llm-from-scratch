"""Generate text from a trained tiny-llm checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .config import ModelConfig
from .model import GPT
from .tokenizer import BPETokenizer
from .utils import resolve_device, set_seed


def load_model(checkpoint_path, device: torch.device) -> tuple[GPT, dict]:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "model" not in ckpt or "model_config" not in ckpt:
        raise ValueError(
            f"{checkpoint_path} is missing 'model' or 'model_config' entries"
        )
    model_cfg = ModelConfig(**ckpt["model_config"])
    model = GPT(model_cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model, ckpt


def generate_text(
    model: GPT,
    tokenizer: BPETokenizer,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int | None = 50,
    top_p: float | None = 0.95,
    device: torch.device | str = "cpu",
) -> str:
    device = torch.device(device)
    ids = tokenizer.encode(prompt)
    if not ids:
        ids = [0]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(
        x,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )
    return tokenizer.decode(out[0].tolist())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate text from a trained tiny-llm checkpoint."
    )
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--tokenizer", default="data/processed/tokenizer.json")
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    if args.seed is not None:
        set_seed(args.seed)
    device = resolve_device(args.device)
    try:
        model, _ = load_model(args.checkpoint, device)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    tokenizer_path = Path(args.tokenizer)
    if not tokenizer_path.exists():
        raise SystemExit(f"error: tokenizer not found: {tokenizer_path}")
    tokenizer = BPETokenizer.load(tokenizer_path)
    top_k = args.top_k if args.top_k > 0 else None
    text = generate_text(
        model,
        tokenizer,
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=top_k,
        top_p=args.top_p,
        device=device,
    )
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
