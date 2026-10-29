"""Phase 3 scaling-law sweep: train several model sizes and fit L(N)."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from .config import Config, load_config
from .model import GPT
from .train import train

FORMULA = "L(N) = E + A * N^(-alpha)"
ALPHA_MIN = 0.02
ALPHA_MAX = 0.8
ALPHA_GRID_POINTS = 2000

SIZES = [
    {"name": "s1", "n_layer": 2, "n_head": 2, "n_embd": 64, "fit": True},
    {"name": "s2", "n_layer": 4, "n_head": 4, "n_embd": 128, "fit": True},
    {"name": "s3", "n_layer": 6, "n_head": 4, "n_embd": 192, "fit": True},
    {"name": "s4", "n_layer": 8, "n_head": 8, "n_embd": 256, "fit": True},
    {"name": "s5", "n_layer": 8, "n_head": 8, "n_embd": 320, "fit": False},
]


def fit_scaling_law(params: list[float], losses: list[float]) -> dict:
    """Fit ``L(N) = E + A * N^(-alpha)`` by grid search over alpha.

    For each alpha on a uniform grid in [0.02, 0.8], ``[A, E]`` is solved by
    linear least squares on design-matrix columns ``[N^(-alpha), 1]``; the
    alpha with the smallest sum of squared errors wins.
    """
    n_arr = np.asarray(params, dtype=np.float64)
    y = np.asarray(losses, dtype=np.float64)
    if n_arr.ndim != 1 or y.ndim != 1:
        raise ValueError("params and losses must be one-dimensional sequences")
    if len(n_arr) != len(y):
        raise ValueError(
            "params and losses must have the same length, "
            f"got {len(n_arr)} and {len(y)}"
        )
    if len(n_arr) < 2:
        raise ValueError(f"at least 2 data points are required, got {len(n_arr)}")
    if not np.all(np.isfinite(n_arr)) or not np.all(np.isfinite(y)):
        raise ValueError("params and losses must be finite")
    if np.any(n_arr <= 0):
        raise ValueError("params must be positive")

    alphas = np.linspace(ALPHA_MIN, ALPHA_MAX, ALPHA_GRID_POINTS)
    ones = np.ones_like(n_arr)
    best_sse = float("inf")
    best_alpha = float(alphas[0])
    best_coef = np.zeros(2, dtype=np.float64)
    for alpha in alphas:
        design = np.column_stack([n_arr ** (-alpha), ones])
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        residual = y - design @ coef
        sse = float(residual @ residual)
        if sse < best_sse:
            best_sse = sse
            best_alpha = float(alpha)
            best_coef = coef

    A = float(best_coef[0])
    E = float(best_coef[1])
    sst = float(np.sum((y - y.mean()) ** 2))
    if sst > 0:
        r_squared = 1.0 - best_sse / sst
    else:
        r_squared = 1.0 if best_sse <= 1e-12 else 0.0
    r_squared = max(0.0, min(1.0, r_squared))
    rmse = math.sqrt(best_sse / len(y))
    return {
        "formula": FORMULA,
        "E": E,
        "A": A,
        "alpha": best_alpha,
        "r_squared": float(r_squared),
        "rmse": float(rmse),
    }


def predict_loss(fit: dict, params: float) -> float:
    """Evaluate a fitted scaling law at ``params`` parameters."""
    params = float(params)
    if not math.isfinite(params) or params <= 0:
        raise ValueError(f"params must be a positive finite number, got {params}")
    return float(fit["E"] + fit["A"] * params ** (-fit["alpha"]))


def _load_effective_config(
    config_path: str | Path,
    max_steps: int | None = None,
    device: str | None = None,
    seed: int | None = None,
) -> Config:
    cfg = load_config(config_path)
    if max_steps is not None:
        cfg.train.max_steps = int(max_steps)
    if device is not None:
        cfg.train.device = str(device)
    if seed is not None:
        cfg.train.seed = int(seed)
    return cfg


def _normalize_sizes(sizes: list[dict] | None) -> list[dict]:
    if sizes is None:
        return [dict(size) for size in SIZES]
    normalized: list[dict] = []
    seen: set[str] = set()
    for i, size in enumerate(sizes):
        if not isinstance(size, dict):
            raise ValueError(
                f"size entry {i} must be a dict, got {type(size).__name__}"
            )
        missing = [
            key
            for key in ("name", "n_layer", "n_head", "n_embd", "fit")
            if key not in size
        ]
        if missing:
            raise ValueError(
                f"size entry {i} is missing key(s): {', '.join(missing)}"
            )
        name = str(size["name"])
        if not name:
            raise ValueError(f"size entry {i} has an empty name")
        if name in seen:
            raise ValueError(f"duplicate size name: {name}")
        seen.add(name)
        entry = {
            "name": name,
            "n_layer": int(size["n_layer"]),
            "n_head": int(size["n_head"]),
            "n_embd": int(size["n_embd"]),
            "fit": bool(size["fit"]),
        }
        for key in ("n_layer", "n_head", "n_embd"):
            if entry[key] < 1:
                raise ValueError(
                    f"size {name!r} has {key}={entry[key]}; must be >= 1"
                )
        normalized.append(entry)
    if not normalized:
        raise ValueError("sizes must contain at least one model size")
    return normalized


def select_sizes(names: str | list[str] | None) -> list[dict]:
    """Filter ``SIZES`` by name, preserving the order of ``SIZES``."""
    if names is None:
        return [dict(size) for size in SIZES]
    if isinstance(names, str):
        requested = [part.strip() for part in names.split(",") if part.strip()]
    else:
        requested = [str(part).strip() for part in names if str(part).strip()]
    if not requested:
        raise ValueError("--sizes must name at least one size")
    known = {size["name"] for size in SIZES}
    unknown = [name for name in requested if name not in known]
    if unknown:
        available = ", ".join(size["name"] for size in SIZES)
        raise ValueError(
            f"unknown size name(s): {', '.join(unknown)}; "
            f"available sizes: {available}"
        )
    wanted = set(requested)
    return [dict(size) for size in SIZES if size["name"] in wanted]


def _read_eval_curve(log_path: Path) -> list[dict]:
    curve: list[dict] = []
    with log_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            curve.append(
                {
                    "step": int(row["step"]),
                    "train_loss": float(row["train_loss"]),
                    "val_loss": float(row["val_loss"]),
                }
            )
    return curve


def _token_count(meta: dict, key: str, path: Path) -> int:
    if key in meta:
        return int(meta[key])
    return path.stat().st_size // np.dtype(np.uint16).itemsize


def run_scaling(
    data_dir="data/phase2/clean",
    out_dir="checkpoints/phase3/scaling",
    results_path="reports/phase3_scaling_results.json",
    config_path="configs/tiny.toml",
    max_steps=3000,
    device=None,
    seed=None,
    sizes=None,
) -> dict:
    """Train each size to a fixed token budget, fit L(N), and predict holdouts."""
    data_dir_arg = str(data_dir)
    data_path = Path(data_dir)
    out_path = Path(out_dir)
    results_file = Path(results_path)
    config_file = Path(config_path)

    missing = [
        name
        for name in ("meta.json", "train.bin", "val.bin")
        if not (data_path / name).exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"missing required data file(s) in {data_path}: {', '.join(missing)}; "
            "run `python -m tiny_llm.experiment` first to build the Phase 2 "
            "cleaned dataset"
        )
    if not config_file.exists():
        raise FileNotFoundError(f"config file not found: {config_path}")

    meta = json.loads((data_path / "meta.json").read_text(encoding="utf-8"))
    if "vocab_size" not in meta:
        raise ValueError(
            f"{data_path / 'meta.json'} is missing required key 'vocab_size'"
        )
    vocab_size = int(meta["vocab_size"])
    train_tokens = _token_count(meta, "train_tokens", data_path / "train.bin")
    val_tokens = _token_count(meta, "val_tokens", data_path / "val.bin")

    base_cfg = _load_effective_config(
        config_file, max_steps=max_steps, device=device, seed=seed
    )
    base_cfg.model.vocab_size = vocab_size

    size_list = _normalize_sizes(sizes)
    fit_sizes = [size for size in size_list if size["fit"]]
    holdout_sizes = [size for size in size_list if not size["fit"]]
    if not fit_sizes:
        raise ValueError(
            "at least one size with fit=True is required to fit the scaling law"
        )
    if not holdout_sizes:
        raise ValueError(
            "at least one size with fit=False is required for the held-out "
            "prediction"
        )

    runs: list[dict] = []
    for size in size_list:
        name = size["name"]
        cfg = _load_effective_config(
            config_file, max_steps=max_steps, device=device, seed=seed
        )
        cfg.model.n_layer = size["n_layer"]
        cfg.model.n_head = size["n_head"]
        cfg.model.n_embd = size["n_embd"]
        cfg.model.vocab_size = vocab_size
        cfg.train.data_dir = data_dir_arg
        run_out_dir = out_path / name
        cfg.train.out_dir = str(run_out_dir)

        train_result = train(cfg)
        eval_curve = _read_eval_curve(run_out_dir / "log.csv")
        if not eval_curve:
            raise ValueError(
                f"training log {run_out_dir / 'log.csv'} contains no eval rows"
            )
        model = GPT(cfg.model)
        params = int(model.num_params())
        non_embedding_params = int(model.num_params(non_embedding=True))
        final_val_loss = float(eval_curve[-1]["val_loss"])
        runs.append(
            {
                "name": name,
                "n_layer": int(cfg.model.n_layer),
                "n_head": int(cfg.model.n_head),
                "n_embd": int(cfg.model.n_embd),
                "fit": bool(size["fit"]),
                "params": params,
                "non_embedding_params": non_embedding_params,
                "train_tokens": train_tokens,
                "val_tokens": val_tokens,
                "best_val_loss": float(train_result["best_val_loss"]),
                "final_val_loss": final_val_loss,
                "final_val_perplexity": math.exp(final_val_loss),
                "elapsed_s": float(train_result["elapsed_s"]),
                "eval_curve": eval_curve,
                "out_dir": str(run_out_dir),
            }
        )

    fit_runs = [run for run in runs if run["fit"]]
    fit_result = fit_scaling_law(
        [run["params"] for run in fit_runs],
        [run["final_val_loss"] for run in fit_runs],
    )
    residuals: list[dict] = []
    for run in fit_runs:
        predicted = predict_loss(fit_result, run["params"])
        residuals.append(
            {
                "name": run["name"],
                "params": run["params"],
                "observed": run["final_val_loss"],
                "predicted": predicted,
                "residual": run["final_val_loss"] - predicted,
            }
        )
    fit_block = {
        "fit_sizes": [run["name"] for run in fit_runs],
        "formula": fit_result["formula"],
        "E": fit_result["E"],
        "A": fit_result["A"],
        "alpha": fit_result["alpha"],
        "r_squared": fit_result["r_squared"],
        "rmse": fit_result["rmse"],
        "residuals": residuals,
    }

    target_name = holdout_sizes[0]["name"]
    target_run = next(run for run in runs if run["name"] == target_name)
    predicted_val_loss = predict_loss(fit_result, target_run["params"])
    observed_val_loss = target_run["final_val_loss"]
    abs_error = abs(predicted_val_loss - observed_val_loss)
    if observed_val_loss != 0:
        rel_error_pct = 100.0 * abs_error / observed_val_loss
    else:
        rel_error_pct = 0.0 if abs_error == 0 else float("inf")
    prediction = {
        "target": target_run["name"],
        "params": target_run["params"],
        "predicted_val_loss": predicted_val_loss,
        "observed_val_loss": observed_val_loss,
        "abs_error": abs_error,
        "rel_error_pct": rel_error_pct,
        "within_5pct": bool(rel_error_pct <= 5.0),
    }

    refit = fit_scaling_law(
        [run["params"] for run in runs],
        [run["final_val_loss"] for run in runs],
    )
    refit_all = {
        "formula": refit["formula"],
        "E": refit["E"],
        "A": refit["A"],
        "alpha": refit["alpha"],
        "r_squared": refit["r_squared"],
        "rmse": refit["rmse"],
    }

    results = {
        "config": {
            "base_config": str(config_path),
            "data_dir": data_dir_arg,
            "max_steps": int(base_cfg.train.max_steps),
            "batch_size": int(base_cfg.train.batch_size),
            "grad_accum_steps": int(base_cfg.train.grad_accum_steps),
            "block_size": int(base_cfg.model.block_size),
            "tokens_seen": int(
                base_cfg.train.max_steps
                * base_cfg.train.batch_size
                * base_cfg.train.grad_accum_steps
                * base_cfg.model.block_size
            ),
            "seed": int(base_cfg.train.seed),
            "vocab_size": vocab_size,
        },
        "runs": runs,
        "fit": fit_block,
        "prediction": prediction,
        "refit_all": refit_all,
    }

    results_file.parent.mkdir(parents=True, exist_ok=True)
    results_file.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    _print_summary(results, results_file)
    return results


def _print_summary(results: dict, results_path: Path) -> None:
    print("Phase 3 scaling-law sweep")
    print(
        f"{'name':<6} {'params':>12} {'final_val_loss':>15} "
        f"{'perplexity':>11} {'elapsed_s':>10}"
    )
    for run in results["runs"]:
        print(
            f"{run['name']:<6} {run['params']:>12,} "
            f"{run['final_val_loss']:>15.4f} "
            f"{run['final_val_perplexity']:>11.3f} "
            f"{run['elapsed_s']:>10.2f}"
        )
    fit = results["fit"]
    print(
        f"fit ({', '.join(fit['fit_sizes'])}): {fit['formula']} | "
        f"E={fit['E']:.4f} A={fit['A']:.4g} alpha={fit['alpha']:.4f} "
        f"R^2={fit['r_squared']:.6f} rmse={fit['rmse']:.4f}"
    )
    pred = results["prediction"]
    print(
        f"prediction ({pred['target']}, params={pred['params']:,}): "
        f"predicted={pred['predicted_val_loss']:.4f} "
        f"observed={pred['observed_val_loss']:.4f} "
        f"error={pred['rel_error_pct']:.2f}% "
        f"within_5pct={pred['within_5pct']}"
    )
    refit = results["refit_all"]
    print(
        f"refit all: E={refit['E']:.4f} A={refit['A']:.4g} "
        f"alpha={refit['alpha']:.4f} R^2={refit['r_squared']:.6f} "
        f"rmse={refit['rmse']:.4f}"
    )
    print(f"results: {results_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Phase 3 scaling-law sweep over model sizes."
    )
    parser.add_argument(
        "--data-dir",
        default="data/phase2/clean",
        help="directory containing meta.json, train.bin, val.bin",
    )
    parser.add_argument(
        "--out-dir",
        default="checkpoints/phase3/scaling",
        help="directory for per-size checkpoints",
    )
    parser.add_argument(
        "--results",
        default="reports/phase3_scaling_results.json",
        help="path to write the results JSON",
    )
    parser.add_argument(
        "--config", default="configs/tiny.toml", help="path to TOML config"
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=3000,
        help="override [train].max_steps",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="override [train].device (auto, cpu, cuda, mps)",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="override [train].seed"
    )
    parser.add_argument(
        "--sizes",
        default=None,
        help="comma-separated size names to run (default: all sizes)",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        sizes = select_sizes(args.sizes) if args.sizes is not None else None
        run_scaling(
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            results_path=args.results,
            config_path=args.config,
            max_steps=args.max_steps,
            device=args.device,
            seed=args.seed,
            sizes=sizes,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
