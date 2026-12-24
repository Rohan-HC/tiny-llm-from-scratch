"""Roofline analysis for the 940k-parameter tiny-llm model.

Computes analytical FLOPs, memory bytes, and arithmetic intensity for prefill
and cached decode at sequence lengths 128 and 512, then compares each case
against estimated RTX 3050 laptop peaks (9 TFLOPS fp32, 72 TFLOPS fp16
tensor, 224 GB/s) to classify it as compute- or memory-bound.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .config import ModelConfig

DEFAULT_PEAK_FP32_TFLOPS = 9.0
DEFAULT_PEAK_FP16_TENSOR_TFLOPS = 72.0
DEFAULT_BANDWIDTH_GBS = 224.0


@dataclass
class RooflineAssumptions:
    """Hardware peak assumptions for the RTX 3050 laptop GPU."""

    gpu: str = "NVIDIA GeForce RTX 3050 Laptop GPU (estimated peaks)"
    peak_fp32_tflops: float = DEFAULT_PEAK_FP32_TFLOPS
    peak_fp16_tensor_tflops: float = DEFAULT_PEAK_FP16_TENSOR_TFLOPS
    bandwidth_gbs: float = DEFAULT_BANDWIDTH_GBS

    def __post_init__(self) -> None:
        if self.peak_fp32_tflops <= 0:
            raise ValueError("peak_fp32_tflops must be positive")
        if self.peak_fp16_tensor_tflops <= 0:
            raise ValueError("peak_fp16_tensor_tflops must be positive")
        if self.bandwidth_gbs <= 0:
            raise ValueError("bandwidth_gbs must be positive")

    @property
    def ridge_point_fp32(self) -> float:
        return self.peak_fp32_tflops * 1000.0 / self.bandwidth_gbs

    @property
    def ridge_point_fp16_tensor(self) -> float:
        return self.peak_fp16_tensor_tflops * 1000.0 / self.bandwidth_gbs


def model_parameter_breakdown(cfg: ModelConfig) -> dict:
    """Analytical parameter count breakdown for a GPT model."""
    C = cfg.n_embd
    L = cfg.n_layer
    V = cfg.vocab_size
    token_embedding = V * C
    position_embedding = 0 if cfg.pos_encoding == "rope" else cfg.block_size * C
    per_layer_attention = 4 * C * C + 4 * C
    per_layer_mlp = 8 * C * C + 5 * C
    per_layer_ln = 4 * C
    per_layer = per_layer_attention + per_layer_mlp + per_layer_ln
    ln_f = 2 * C
    total = token_embedding + position_embedding + L * per_layer + ln_f
    non_embedding = total - token_embedding - position_embedding
    return {
        "token_embedding": token_embedding,
        "position_embedding": position_embedding,
        "per_layer_attention": per_layer_attention,
        "per_layer_mlp": per_layer_mlp,
        "per_layer_ln": per_layer_ln,
        "per_layer": per_layer,
        "ln_f": ln_f,
        "total": total,
        "non_embedding": non_embedding,
    }


def compute_roofline_case(
    cfg: ModelConfig,
    seq_len: int,
    phase: str,
    *,
    bytes_per_value: int = 4,
    include_score_traffic: bool = False,
) -> dict:
    """Compute FLOPs, bytes, and arithmetic intensity for one case.

    ``phase`` is ``"prefill"`` (``seq_len`` prompt tokens processed in one
    forward) or ``"decode"`` (one new token with a KV cache of length
    ``seq_len``).  Attention FLOPs use the dense ``T x T`` score matrix that
    the explicit implementation materialises; causal masking would roughly
    halve the attention term.
    """
    if phase not in ("prefill", "decode"):
        raise ValueError(f"phase must be 'prefill' or 'decode', got {phase!r}")
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    C = cfg.n_embd
    L = cfg.n_layer
    V = cfg.vocab_size
    H = cfg.n_head
    T = int(seq_len)
    params = model_parameter_breakdown(cfg)
    total_params = params["total"]

    linear_flops_per_token = 2 * (L * 12 * C * C + C * V)
    bias_flops_per_token = L * 9 * C
    ln_flops_per_token = (2 * L + 1) * 4 * C
    per_token_flops = (
        linear_flops_per_token + bias_flops_per_token + ln_flops_per_token
    )
    if phase == "prefill":
        tokens = T
        attention_flops = L * 4 * T * T * C
        kv_tokens = T
        output_tokens = T
    else:
        tokens = 1
        attention_flops = L * 4 * T * C
        kv_tokens = T + 1
        output_tokens = 1
    flops = tokens * per_token_flops + attention_flops

    weight_bytes = total_params * bytes_per_value
    kv_bytes = 2 * L * kv_tokens * C * bytes_per_value
    output_bytes = output_tokens * V * bytes_per_value
    score_traffic_bytes = 0
    if include_score_traffic:
        score_traffic_bytes = (
            3 * L * H * (T * T if phase == "prefill" else T) * bytes_per_value
        )
    total_bytes = weight_bytes + kv_bytes + output_bytes + score_traffic_bytes
    arithmetic_intensity = flops / total_bytes
    return {
        "phase": phase,
        "seq_len": T,
        "tokens": tokens,
        "params": total_params,
        "flops": flops,
        "flops_breakdown": {
            "linear_per_token": linear_flops_per_token,
            "bias_per_token": bias_flops_per_token,
            "layernorm_per_token": ln_flops_per_token,
            "per_token_total": per_token_flops,
            "token_count": tokens,
            "attention": attention_flops,
        },
        "bytes": total_bytes,
        "bytes_breakdown": {
            "weights": weight_bytes,
            "kv_cache": kv_bytes,
            "output_logits": output_bytes,
            "attention_scores": score_traffic_bytes,
        },
        "arithmetic_intensity": arithmetic_intensity,
        "include_score_traffic": include_score_traffic,
    }


def classify_bound(
    flops: float,
    bytes_moved: float,
    peak_tflops: float,
    bandwidth_gbs: float,
) -> dict:
    """Classify a case as compute- or memory-bound and estimate latency."""
    ridge_point = peak_tflops * 1000.0 / bandwidth_gbs
    arithmetic_intensity = flops / bytes_moved
    compute_time_s = flops / (peak_tflops * 1e12)
    memory_time_s = bytes_moved / (bandwidth_gbs * 1e9)
    bound = "compute" if arithmetic_intensity >= ridge_point else "memory"
    theoretical_time_s = max(compute_time_s, memory_time_s)
    return {
        "arithmetic_intensity": arithmetic_intensity,
        "ridge_point": ridge_point,
        "bound": bound,
        "compute_time_ms": compute_time_s * 1000.0,
        "memory_time_ms": memory_time_s * 1000.0,
        "theoretical_ms": theoretical_time_s * 1000.0,
    }


def run_roofline_analysis(
    model_config: ModelConfig | None = None,
    *,
    seq_lens: tuple[int, ...] | list[int] = (128, 512),
    assumptions: RooflineAssumptions | None = None,
    checkpoint: str | Path | None = None,
    results_path: str | Path = "reports/phase9_roofline_results.json",
) -> dict:
    """Run the roofline analysis and write the Phase 9 JSON report."""
    results_path = Path(results_path)
    assumptions = assumptions or RooflineAssumptions()
    checkpoint_used = None
    if model_config is None:
        if checkpoint is not None and Path(checkpoint).exists():
            ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model_config = ModelConfig(**ckpt["model_config"])
            checkpoint_used = str(checkpoint)
        else:
            model_config = ModelConfig()
    params = model_parameter_breakdown(model_config)
    cases: list[dict] = []
    for phase in ("prefill", "decode"):
        for seq_len in seq_lens:
            seq_len = int(seq_len)
            fp32 = compute_roofline_case(
                model_config, seq_len, phase, bytes_per_value=4
            )
            fp32_scores = compute_roofline_case(
                model_config,
                seq_len,
                phase,
                bytes_per_value=4,
                include_score_traffic=True,
            )
            fp16 = compute_roofline_case(
                model_config, seq_len, phase, bytes_per_value=2
            )
            fp16_scores = compute_roofline_case(
                model_config,
                seq_len,
                phase,
                bytes_per_value=2,
                include_score_traffic=True,
            )
            fp32_bound = classify_bound(
                fp32["flops"],
                fp32["bytes"],
                assumptions.peak_fp32_tflops,
                assumptions.bandwidth_gbs,
            )
            fp32_scores_bound = classify_bound(
                fp32_scores["flops"],
                fp32_scores["bytes"],
                assumptions.peak_fp32_tflops,
                assumptions.bandwidth_gbs,
            )
            fp16_bound = classify_bound(
                fp16["flops"],
                fp16["bytes"],
                assumptions.peak_fp16_tensor_tflops,
                assumptions.bandwidth_gbs,
            )
            fp16_scores_bound = classify_bound(
                fp16_scores["flops"],
                fp16_scores["bytes"],
                assumptions.peak_fp16_tensor_tflops,
                assumptions.bandwidth_gbs,
            )
            tokens = fp32["tokens"]
            cases.append(
                {
                    "phase": phase,
                    "seq_len": seq_len,
                    "tokens": tokens,
                    "flops": fp32["flops"],
                    "flops_breakdown": fp32["flops_breakdown"],
                    "fp32": {
                        "bytes": fp32["bytes"],
                        "bytes_breakdown": fp32["bytes_breakdown"],
                        "arithmetic_intensity": fp32_bound["arithmetic_intensity"],
                        "ridge_point": fp32_bound["ridge_point"],
                        "bound": fp32_bound["bound"],
                        "compute_time_ms": fp32_bound["compute_time_ms"],
                        "memory_time_ms": fp32_bound["memory_time_ms"],
                        "theoretical_ms": fp32_bound["theoretical_ms"],
                        "theoretical_tokens_per_s": tokens
                        / max(fp32_bound["theoretical_ms"] / 1000.0, 1e-12),
                        "with_score_traffic": {
                            "bytes": fp32_scores["bytes"],
                            "arithmetic_intensity": fp32_scores_bound[
                                "arithmetic_intensity"
                            ],
                            "bound": fp32_scores_bound["bound"],
                            "theoretical_ms": fp32_scores_bound["theoretical_ms"],
                        },
                    },
                    "fp16": {
                        "bytes": fp16["bytes"],
                        "bytes_breakdown": fp16["bytes_breakdown"],
                        "arithmetic_intensity": fp16_bound["arithmetic_intensity"],
                        "ridge_point": fp16_bound["ridge_point"],
                        "bound": fp16_bound["bound"],
                        "compute_time_ms": fp16_bound["compute_time_ms"],
                        "memory_time_ms": fp16_bound["memory_time_ms"],
                        "theoretical_ms": fp16_bound["theoretical_ms"],
                        "theoretical_tokens_per_s": tokens
                        / max(fp16_bound["theoretical_ms"] / 1000.0, 1e-12),
                        "with_score_traffic": {
                            "bytes": fp16_scores["bytes"],
                            "arithmetic_intensity": fp16_scores_bound[
                                "arithmetic_intensity"
                            ],
                            "bound": fp16_scores_bound["bound"],
                            "theoretical_ms": fp16_scores_bound["theoretical_ms"],
                        },
                    },
                }
            )

    summary: dict = {
        "params": params["total"],
        "non_embedding_params": params["non_embedding"],
        "position_embedding_params": params["position_embedding"],
        "ridge_point_fp32": assumptions.ridge_point_fp32,
        "ridge_point_fp16_tensor": assumptions.ridge_point_fp16_tensor,
    }
    for case in cases:
        key = f"{case['phase']}_{case['seq_len']}"
        summary[f"{key}_flops"] = case["flops"]
        summary[f"{key}_ai_fp32"] = case["fp32"]["arithmetic_intensity"]
        summary[f"{key}_bound_fp32"] = case["fp32"]["bound"]
        summary[f"{key}_ai_fp16"] = case["fp16"]["arithmetic_intensity"]
        summary[f"{key}_bound_fp16_tensor"] = case["fp16"]["bound"]
        summary[f"{key}_bound_fp32_with_scores"] = case["fp32"][
            "with_score_traffic"
        ]["bound"]
        summary[f"{key}_bound_fp16_tensor_with_scores"] = case["fp16"][
            "with_score_traffic"
        ]["bound"]

    prefill_cases = [case for case in cases if case["phase"] == "prefill"]
    decode_cases = [case for case in cases if case["phase"] == "decode"]
    prefill_first, prefill_last = prefill_cases[0], prefill_cases[-1]
    decode_first, decode_last = decode_cases[0], decode_cases[-1]
    decode_ai_first = decode_first["fp32"]["arithmetic_intensity"]
    decode_ai_last = decode_last["fp32"]["arithmetic_intensity"]
    if abs(decode_ai_last - decode_ai_first) < 0.01:
        decode_ai_text = f"AI ~{decode_ai_first:.2f}"
    else:
        decode_ai_text = f"AI {decode_ai_first:.2f}-{decode_ai_last:.2f}"
    verdict = (
        f"Decode is memory-bound at seq {decode_first['seq_len']} and "
        f"{decode_last['seq_len']} ({decode_ai_text} FLOP/B vs ridge "
        f"{assumptions.ridge_point_fp32:.1f} fp32 / "
        f"{assumptions.ridge_point_fp16_tensor:.1f} fp16-tensor); prefill is "
        f"{prefill_first['fp32']['bound']}-bound in fp32 at seq "
        f"{prefill_first['seq_len']} "
        f"(AI {prefill_first['fp32']['arithmetic_intensity']:.1f}) and "
        f"{prefill_last['fp32']['bound']}-bound at seq {prefill_last['seq_len']} "
        f"(AI {prefill_last['fp32']['arithmetic_intensity']:.1f}), but "
        f"{prefill_first['fp16']['bound']}-bound in fp16 tensor at seq "
        f"{prefill_first['seq_len']} "
        f"(AI {prefill_first['fp16']['arithmetic_intensity']:.1f}) and "
        f"{prefill_last['fp16']['bound']}-bound at seq {prefill_last['seq_len']} "
        f"(AI {prefill_last['fp16']['arithmetic_intensity']:.1f})"
    )
    if (
        prefill_first["fp32"]["with_score_traffic"]["bound"] == "memory"
        and prefill_last["fp32"]["with_score_traffic"]["bound"] == "memory"
    ):
        verdict += (
            "; counting explicit attention score-matrix traffic makes prefill "
            "memory-bound at both lengths"
        )
    report = {
        "verdict": verdict,
        "summary": summary,
        "assumptions": {
            **asdict(assumptions),
            "ridge_point_fp32": assumptions.ridge_point_fp32,
            "ridge_point_fp16_tensor": assumptions.ridge_point_fp16_tensor,
            "flops_counting": (
                "2 FLOPs per multiply-add; dense (non-causal-halved) attention; "
                "biases and LayerNorm estimated; lm_head applied to every prefill "
                "token and one decode token"
            ),
            "bytes_counting": (
                "weights read once per forward + KV cache traffic + logits output; "
                "explicit attention score-matrix traffic reported separately"
            ),
            "decode_definition": (
                "one new token with a KV cache at context length seq_len"
            ),
            "seq_512_note": (
                "the 940k checkpoint has block_size 128; seq 512 assumes extending "
                "block_size (or using RoPE) to 512"
            ),
        },
        "model": {
            "config": model_config.__dict__,
            "params": params,
            "checkpoint_used": checkpoint_used,
        },
        "cases": cases,
        "caveats": [
            "Peak numbers are estimates for an RTX 3050 Laptop GPU (9 TFLOPS fp32, 72 TFLOPS fp16 tensor, 224 GB/s).",
            "FLOPs count dense attention without causal halving; explicit attention score-matrix traffic is reported separately and makes prefill memory-bound.",
            "The 940k checkpoint has block_size 128; seq 512 assumes extending block_size or using RoPE.",
        ],
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _parse_seq_lens(value: str) -> tuple[int, ...]:
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("seq-lens must contain at least one int")
    try:
        return tuple(int(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid seq-lens: {value!r}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Roofline analysis for the 940k tiny-llm model."
    )
    parser.add_argument("--checkpoint", default="checkpoints/phase2/clean/best.pt")
    parser.add_argument("--seq-lens", type=_parse_seq_lens, default=(128, 512))
    parser.add_argument("--peak-fp32-tflops", type=float, default=DEFAULT_PEAK_FP32_TFLOPS)
    parser.add_argument(
        "--peak-fp16-tensor-tflops",
        type=float,
        default=DEFAULT_PEAK_FP16_TENSOR_TFLOPS,
    )
    parser.add_argument("--bandwidth-gbs", type=float, default=DEFAULT_BANDWIDTH_GBS)
    parser.add_argument("--results", default="reports/phase9_roofline_results.json")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    assumptions = RooflineAssumptions(
        peak_fp32_tflops=args.peak_fp32_tflops,
        peak_fp16_tensor_tflops=args.peak_fp16_tensor_tflops,
        bandwidth_gbs=args.bandwidth_gbs,
    )
    report = run_roofline_analysis(
        seq_lens=args.seq_lens,
        assumptions=assumptions,
        checkpoint=args.checkpoint,
        results_path=args.results,
    )
    print(report["verdict"])
    for key, value in report["summary"].items():
        print(f"  {key}: {value}")
    print(f"results: {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
