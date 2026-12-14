"""One-command Phase 6 interpretability runner.

Runs the repeated-sentence copying behavior task, attention-pattern head
scores, activation patching, and head ablation on a trained checkpoint,
writes the results JSON, and renders the Phase 6 markdown report and charts
via :func:`tiny_llm.phase6_report.build_report`.
"""

from __future__ import annotations

import argparse
import json
import numbers
import random
from pathlib import Path

import torch

from .ablation import run_ablation_experiment
from .circuits import (
    attention_patterns,
    build_copy_task,
    evaluate_copying,
    head_scores,
)
from .generate import load_model
from .patching import run_patching_experiment
from .tokenizer import BPETokenizer
from .utils import resolve_device

DEFAULT_CHECKPOINT = "checkpoints/phase2/clean/best.pt"
DEFAULT_TOKENIZER = "data/phase2/tokenizer.json"
DEFAULT_CLEANED_DIR = "data/cleaned"
DEFAULT_RESULTS = "reports/phase6_results.json"
DEFAULT_REPORT = "reports/phase6.md"
DEFAULT_CHART_DIR = "reports"


def _normalize_head_pairs(
    heads, n_layer: int, n_head: int, name: str = "heads"
) -> list[tuple[int, int]]:
    """Validate and deduplicate ``(layer, head)`` pairs, preserving order."""
    try:
        entries = list(heads)
    except TypeError as exc:
        raise ValueError(
            f"{name} must be an iterable of (layer, head) pairs"
        ) from exc
    normalized: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for entry in entries:
        if isinstance(entry, (str, bytes)):
            raise ValueError(
                f"{name} entries must be (layer, head) pairs, got {entry!r}"
            )
        try:
            layer, head = entry
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{name} entries must be (layer, head) pairs, got {entry!r}"
            ) from exc
        if isinstance(layer, bool) or not isinstance(layer, numbers.Integral):
            raise ValueError(f"{name} layer must be an int, got {layer!r}")
        if isinstance(head, bool) or not isinstance(head, numbers.Integral):
            raise ValueError(f"{name} head must be an int, got {head!r}")
        layer_index, head_index = int(layer), int(head)
        if not 0 <= layer_index < n_layer:
            raise ValueError(
                f"{name} layer {layer_index} is out of range for model with "
                f"{n_layer} layers"
            )
        if not 0 <= head_index < n_head:
            raise ValueError(
                f"{name} head {head_index} is out of range for model with "
                f"{n_head} heads"
            )
        pair = (layer_index, head_index)
        if pair not in seen:
            seen.add(pair)
            normalized.append(pair)
    return normalized


def _format_heads(heads) -> str:
    labels = [f"L{int(layer)}H{int(head)}" for layer, head in heads]
    return ", ".join(labels) if labels else "none"


def _format_heads_arg(heads) -> str:
    return ",".join(f"{int(layer)}:{int(head)}" for layer, head in heads)


def _parse_heads(text: str, flag_name: str = "heads") -> list[tuple[int, int]]:
    """Parse a comma-separated ``layer:head`` list from the CLI."""
    parts = [part.strip() for part in str(text).split(",")]
    parts = [part for part in parts if part]
    if not parts:
        raise ValueError(
            f"{flag_name} must contain at least one layer:head pair"
        )
    heads: list[tuple[int, int]] = []
    for part in parts:
        if ":" not in part:
            raise ValueError(
                f"invalid head pair {part!r} in {text!r}; expected 'layer:head'"
            )
        layer_text, head_text = part.split(":", 1)
        try:
            layer = int(layer_text.strip())
            head = int(head_text.strip())
        except ValueError as exc:
            raise ValueError(
                f"invalid head pair {part!r} in {text!r}; expected integer "
                "'layer:head'"
            ) from exc
        heads.append((layer, head))
    return heads


def _find_combined_row(combined, keyword: str):
    for row in combined or []:
        if not isinstance(row, dict):
            continue
        if keyword in str(row.get("name", "")).lower():
            return row
    return None


def _first_copy_row(patching: dict):
    rows = (patching or {}).get("first_copy") or []
    for row in rows:
        if isinstance(row, dict) and row.get("layer") == 0:
            return row
    for row in rows:
        if isinstance(row, dict):
            return row
    return None


def _build_circuit_summary(
    heads: dict,
    ablation: dict,
    patching: dict,
    candidate_heads,
) -> str:
    top_prev = (heads or {}).get("top_prev_token") or []
    prev_heads = [
        (int(entry["layer"]), int(entry["head"]))
        for entry in top_prev[:2]
        if isinstance(entry, dict)
        and entry.get("layer") is not None
        and entry.get("head") is not None
    ]
    prev_label = _format_heads(prev_heads)
    cand_label = _format_heads(candidate_heads)

    baseline = (ablation or {}).get("baseline") or {}
    combined = (ablation or {}).get("combined") or []
    base_adv = baseline.get("copying_advantage")
    cand_row = _find_combined_row(combined, "candidate")
    ctrl_row = _find_combined_row(combined, "control")
    cand_adv = cand_row.get("copying_advantage") if cand_row else None
    ctrl_adv = ctrl_row.get("copying_advantage") if ctrl_row else None

    if base_adv is not None and cand_adv is not None:
        ablation_phrase = (
            "ablating the candidate set changes the copying advantage from "
            f"{float(base_adv):+.3f} to {float(cand_adv):+.3f}"
        )
        if ctrl_adv is not None:
            ablation_phrase += f" (control set {float(ctrl_adv):+.3f})"
        else:
            ablation_phrase += " (no control set)"
    elif cand_adv is not None:
        ablation_phrase = (
            "ablating the candidate set leaves the copying advantage at "
            f"{float(cand_adv):+.3f}"
        )
        if ctrl_adv is not None:
            ablation_phrase += f" (control set {float(ctrl_adv):+.3f})"
    elif base_adv is not None:
        ablation_phrase = (
            f"ablation baseline copying advantage is {float(base_adv):+.3f} "
            "(candidate-set row missing)"
        )
    else:
        ablation_phrase = "ablation results are unavailable"

    first_row = _first_copy_row(patching)
    if first_row is not None and first_row.get("recovery") is not None:
        layer = int(first_row.get("layer", 0))
        recovery = float(first_row["recovery"])
        patching_phrase = (
            f"patching the clean first-copy residual after block {layer} "
            f"recovers {recovery:.0%} of the copying accuracy"
        )
    elif first_row is not None:
        layer = int(first_row.get("layer", 0))
        patching_phrase = (
            f"patching the clean first-copy residual after block {layer} "
            "has no recovery estimate"
        )
    else:
        patching_phrase = "patching results are unavailable"

    return (
        f"Previous-token heads {prev_label} feed induction-like heads "
        f"{cand_label}; {ablation_phrase}, and {patching_phrase}."
    )


def _reproduce_command(
    *,
    checkpoint,
    tokenizer_path,
    cleaned_dir,
    results_path,
    report_path,
    chart_dir,
    device,
    seed,
    n_sentences,
    min_tokens,
    max_tokens,
    candidate_heads,
    control_heads,
    render_report,
) -> str:
    parts = [
        "python -m tiny_llm.interpret",
        f"--checkpoint {checkpoint}",
        f"--tokenizer {tokenizer_path}",
        f"--cleaned-dir {cleaned_dir}",
        f"--results {results_path}",
        f"--report {report_path}",
        f"--chart-dir {chart_dir}",
        f"--device {device}",
        f"--seed {int(seed)}",
        f"--n-sentences {int(n_sentences)}",
        f"--min-tokens {int(min_tokens)}",
        f"--max-tokens {int(max_tokens)}",
    ]
    if candidate_heads is not None:
        parts.append(f"--candidate-heads {_format_heads_arg(candidate_heads)}")
    if control_heads is not None:
        parts.append(f"--control-heads {_format_heads_arg(control_heads)}")
    if not render_report:
        parts.append("--no-report")
    return " ".join(parts)


def run_interpretability(
    checkpoint=DEFAULT_CHECKPOINT,
    tokenizer_path=DEFAULT_TOKENIZER,
    cleaned_dir=DEFAULT_CLEANED_DIR,
    results_path=DEFAULT_RESULTS,
    report_path=DEFAULT_REPORT,
    chart_dir=DEFAULT_CHART_DIR,
    device="auto",
    seed=1337,
    n_sentences=128,
    min_tokens=8,
    max_tokens=40,
    candidate_heads=None,
    control_heads=None,
    render_report=True,
) -> dict:
    """Run the Phase 6 interpretability pipeline and write results/report.

    Loads the checkpoint and tokenizer, builds the repeated-sentence copying
    task from ``<cleaned_dir>/val.txt``, evaluates copying behavior, scores
    every attention head, selects candidate induction-like heads (top 2 by
    default) and low-scoring control heads (4 by default), captures attention
    patterns for the candidates plus the top previous-token head, runs
    activation patching and head ablation, writes the results JSON to
    ``results_path``, and renders the report via
    :func:`tiny_llm.phase6_report.build_report` when ``render_report`` is
    true. Returns the assembled results dict.
    """
    resolved_device = resolve_device(str(device))
    tokenizer = BPETokenizer.load(tokenizer_path)
    model, _ = load_model(checkpoint, resolved_device)
    dtype_name = "float32"
    if resolved_device.type == "cuda" and torch.cuda.is_bf16_supported():
        model = model.to(dtype=torch.bfloat16)
        dtype_name = "bfloat16"
    else:
        model = model.to(dtype=torch.float32)
    model.eval()
    params = sum(param.numel() for param in model.parameters())

    n_layer = len(model.blocks)
    n_head = int(model.cfg.n_head)
    all_heads = [
        (layer, head)
        for layer in range(n_layer)
        for head in range(n_head)
    ]
    candidate = (
        _normalize_head_pairs(
            candidate_heads, n_layer, n_head, "candidate_heads"
        )
        if candidate_heads is not None
        else None
    )
    control = (
        _normalize_head_pairs(
            control_heads, n_layer, n_head, "control_heads"
        )
        if control_heads is not None
        else None
    )

    task = build_copy_task(
        Path(cleaned_dir) / "val.txt",
        tokenizer,
        n_sentences=n_sentences,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        seed=seed,
    )
    required_input = 2 * int(task["max_len"]) - 1
    if required_input > int(model.cfg.block_size):
        raise ValueError(
            f"copy task needs {required_input} input tokens but model "
            f"block_size is {model.cfg.block_size}; lower max_tokens or use "
            "a model with a larger block_size"
        )

    behavior = evaluate_copying(model, task, resolved_device)
    heads = head_scores(model, task, resolved_device)

    if candidate is None:
        candidate = [
            (int(entry["layer"]), int(entry["head"]))
            for entry in (heads.get("top_induction") or [])[:2]
        ]
    candidate_set = set(candidate)

    if control is None:
        prev_pairs = {
            (int(entry["layer"]), int(entry["head"]))
            for entry in (heads.get("top_prev_token") or [])[:2]
        }
        ranked = sorted(
            (
                (float(heads["induction"][layer][head]), layer, head)
                for layer, head in all_heads
            ),
            key=lambda item: (item[0], item[1], item[2]),
        )
        control = []
        for _, layer, head in ranked:
            if (layer, head) in candidate_set or (layer, head) in prev_pairs:
                continue
            control.append((layer, head))
            if len(control) >= 4:
                break
    control_set = set(control)

    excluded = candidate_set | control_set
    pool = [pair for pair in all_heads if pair not in excluded]
    rng = random.Random(seed)
    random_heads = rng.sample(pool, min(len(candidate), len(pool)))

    attention_heads = list(candidate)
    top_prev = heads.get("top_prev_token") or []
    if top_prev:
        prev_pair = (int(top_prev[0]["layer"]), int(top_prev[0]["head"]))
        if prev_pair not in attention_heads:
            attention_heads.append(prev_pair)
    attention = attention_patterns(
        model, task, resolved_device, attention_heads, max_sentences=4
    )

    patching = run_patching_experiment(model, task, resolved_device)
    ablation = run_ablation_experiment(
        model,
        task,
        resolved_device,
        candidate,
        control_heads=control,
        random_heads=random_heads,
        seed=seed,
    )

    summary = _build_circuit_summary(heads, ablation, patching, candidate)

    config = {
        "checkpoint": str(checkpoint),
        "tokenizer": str(tokenizer_path),
        "cleaned_dir": str(cleaned_dir),
        "device": str(resolved_device),
        "dtype": dtype_name,
        "seed": int(seed),
        "params": int(params),
        "block_size": int(model.cfg.block_size),
        "n_sentences": int(task["n_sentences"]),
        "reproduce": _reproduce_command(
            checkpoint=checkpoint,
            tokenizer_path=tokenizer_path,
            cleaned_dir=cleaned_dir,
            results_path=results_path,
            report_path=report_path,
            chart_dir=chart_dir,
            device=resolved_device,
            seed=seed,
            n_sentences=n_sentences,
            min_tokens=min_tokens,
            max_tokens=max_tokens,
            candidate_heads=candidate if candidate_heads is not None else None,
            control_heads=control if control_heads is not None else None,
            render_report=render_report,
        ),
    }
    results = {
        "config": config,
        "behavior": behavior,
        "heads": heads,
        "attention": attention,
        "patching": patching,
        "ablation": ablation,
        "circuit": {
            "candidate_heads": [[layer, head] for layer, head in candidate],
            "control_heads": [[layer, head] for layer, head in control],
            "summary": summary,
        },
    }

    results_path = Path(results_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    if render_report:
        from .phase6_report import build_report

        build_report(results_path, out_path=report_path, chart_dir=chart_dir)
    return results


def _fmt_float(value, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def _fmt_signed(value, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):+.{digits}f}"


def _format_top_heads(entries, limit: int = 2) -> str:
    parts = []
    for entry in (entries or [])[:limit]:
        if not isinstance(entry, dict):
            continue
        layer, head = entry.get("layer"), entry.get("head")
        if layer is None or head is None:
            continue
        label = f"L{int(layer)}H{int(head)}"
        score = entry.get("score")
        if score is not None:
            label += f" ({float(score):.3f})"
        parts.append(label)
    return ", ".join(parts) if parts else "n/a"


def _print_summary(
    results: dict,
    results_path,
    report_path,
    chart_dir,
    render_report: bool = True,
) -> None:
    behavior = results.get("behavior") or {}
    heads = results.get("heads") or {}
    patching = results.get("patching") or {}
    ablation = results.get("ablation") or {}

    n = behavior.get("n_sentences")
    n_text = f" (n={int(n)})" if n is not None else ""
    print("Phase 6 interpretability summary")
    print(
        "  behavior: "
        f"clean={_fmt_float(behavior.get('clean_accuracy'))} "
        f"corrupt={_fmt_float(behavior.get('corrupt_accuracy'))} "
        f"advantage={_fmt_signed(behavior.get('copying_advantage'))}"
        f"{n_text}"
    )
    print(
        "  top induction heads: "
        f"{_format_top_heads(heads.get('top_induction'))}"
    )
    print(
        "  top prev-token heads: "
        f"{_format_top_heads(heads.get('top_prev_token'))}"
    )

    first_row = _first_copy_row(patching)
    if first_row is not None and first_row.get("recovery") is not None:
        layer = int(first_row.get("layer", 0))
        recovery = float(first_row["recovery"])
        print(
            f"  patching first-copy recovery after block {layer}: "
            f"{recovery:.3f} ({recovery:.0%})"
        )
    else:
        print("  patching first-copy recovery after block 0: n/a")

    baseline = ablation.get("baseline") or {}
    combined = ablation.get("combined") or []
    cand_row = _find_combined_row(combined, "candidate")
    ctrl_row = _find_combined_row(combined, "control")
    print(
        "  ablation advantage: "
        f"baseline={_fmt_signed(baseline.get('copying_advantage'))} "
        "candidate="
        f"{_fmt_signed(cand_row.get('copying_advantage') if cand_row else None)} "
        "control="
        f"{_fmt_signed(ctrl_row.get('copying_advantage') if ctrl_row else None)}"
    )
    print(f"  results: {results_path}")
    if render_report:
        print(f"  report: {report_path}")
        print(f"  charts: {chart_dir}")
    else:
        print("  report: skipped (--no-report)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Phase 6 interpretability pipeline."
    )
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
        help=f"model checkpoint (default: {DEFAULT_CHECKPOINT})",
    )
    parser.add_argument(
        "--tokenizer",
        default=DEFAULT_TOKENIZER,
        help=f"tokenizer JSON (default: {DEFAULT_TOKENIZER})",
    )
    parser.add_argument(
        "--cleaned-dir",
        default=DEFAULT_CLEANED_DIR,
        help=f"directory containing val.txt (default: {DEFAULT_CLEANED_DIR})",
    )
    parser.add_argument(
        "--results",
        default=DEFAULT_RESULTS,
        help=f"results JSON output path (default: {DEFAULT_RESULTS})",
    )
    parser.add_argument(
        "--report",
        default=DEFAULT_REPORT,
        help=f"markdown report output path (default: {DEFAULT_REPORT})",
    )
    parser.add_argument(
        "--chart-dir",
        default=DEFAULT_CHART_DIR,
        help=f"directory for chart PNGs (default: {DEFAULT_CHART_DIR})",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="device to run on (auto, cpu, cuda, mps)",
    )
    parser.add_argument(
        "--seed", type=int, default=1337, help="random seed (default: 1337)"
    )
    parser.add_argument(
        "--n-sentences",
        type=int,
        default=128,
        help="number of held-out sentences (default: 128)",
    )
    parser.add_argument(
        "--min-tokens",
        type=int,
        default=8,
        help="minimum sentence length in tokens (default: 8)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=40,
        help="maximum sentence length in tokens (default: 40)",
    )
    parser.add_argument(
        "--candidate-heads",
        default=None,
        help="comma-separated layer:head pairs, e.g. '2:3,3:3'",
    )
    parser.add_argument(
        "--control-heads",
        default=None,
        help="comma-separated layer:head pairs, e.g. '0:1,0:3'",
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="write results JSON only; skip the markdown report and charts",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        candidate_heads = (
            _parse_heads(args.candidate_heads, "--candidate-heads")
            if args.candidate_heads is not None
            else None
        )
        control_heads = (
            _parse_heads(args.control_heads, "--control-heads")
            if args.control_heads is not None
            else None
        )
        results = run_interpretability(
            checkpoint=args.checkpoint,
            tokenizer_path=args.tokenizer,
            cleaned_dir=args.cleaned_dir,
            results_path=args.results,
            report_path=args.report,
            chart_dir=args.chart_dir,
            device=args.device,
            seed=args.seed,
            n_sentences=args.n_sentences,
            min_tokens=args.min_tokens,
            max_tokens=args.max_tokens,
            candidate_heads=candidate_heads,
            control_heads=control_heads,
            render_report=not args.no_report,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    _print_summary(
        results,
        args.results,
        args.report,
        args.chart_dir,
        render_report=not args.no_report,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
