"""Render the Phase 5 evaluation report and charts.

The report reads the JSON produced by ``tiny_llm.eval_suite`` and renders a
markdown summary with confidence intervals, calibration tables, a failure
taxonomy, seed-sweep variance, and three matplotlib charts.

Ambiguities in the input schema are resolved as follows:

* ``perplexity.ci`` may be on either the loss or the perplexity scale.  We
  compare ``ci["estimate"]`` with ``loss`` and ``perplexity`` and exponentiate
  a loss-scale interval so the report always shows a perplexity-scale CI (and
  the matching loss-scale CI).
* Category ``rate`` values are displayed as provided; if a category omits
  ``rate`` it falls back to ``count / total``.
* Only the first ``MAX_GENERATION_SAMPLES`` generation records are shown in
  the sample table; the rest remain in the JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path

DEFAULT_RESULTS = "reports/phase5_results.json"
DEFAULT_OUT = "reports/phase5.md"
DEFAULT_CHART_DIR = "reports"

PRODUCER = "python -m tiny_llm.eval_suite"

ECE_TARGET = 0.1

MAX_GENERATION_SAMPLES = 8
PROMPT_LIMIT = 60
CONTINUATION_LIMIT = 80
RATIONALE_LIMIT = 80
EXAMPLE_LIMIT = 100

CHART_FILES = {
    "calibration": "phase5_calibration.png",
    "failures": "phase5_failures.png",
    "seeds": "phase5_seeds.png",
}


def _load_json(path: str | Path, producer: str) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"missing input file: {path} (generate it with `{producer}`)"
        )
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _fmt_int(value) -> str:
    return f"{int(value):,}"


def _fmt_loss(value) -> str:
    return f"{float(value):.4f}"


def _fmt_ppl(value) -> str:
    return f"{float(value):,.2f}"


def _fmt_score(value) -> str:
    return f"{float(value):.2f}"


def _fmt_ece(value) -> str:
    return f"{float(value):.3f}"


def _fmt_signed(value) -> str:
    return f"{float(value):+.3f}"


def _fmt_pct(value) -> str:
    return f"{float(value):.1f}%"


def _to_pct(value) -> float:
    value = float(value)
    if 0.0 <= value <= 1.0:
        return value * 100.0
    return value


def _fmt_confidence(value) -> str:
    value = float(value)
    if 0.0 < value <= 1.0:
        return f"{value * 100:.0f}%"
    return f"{value:.0f}%"


def _safe_ratio(num, den) -> float:
    num = float(num)
    den = float(den)
    return num / den if den > 0 else 0.0


def _path_text(value) -> str:
    return str(value).replace("\\", "/")


def _truncate(text, limit: int) -> str:
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    if limit <= 1:
        return text[:limit]
    return text[: limit - 1].rstrip() + "…"


def _table_text(text, limit: int) -> str:
    return _truncate(text, limit).replace("|", "\\|")


def _relative_chart_link(chart_path: Path, out_path: Path) -> str:
    try:
        rel = os.path.relpath(chart_path.resolve(), out_path.parent.resolve())
    except ValueError:
        rel = chart_path.name
    return Path(rel).as_posix()


def _perplexity_ci(ppl: dict) -> dict | None:
    """Return loss- and perplexity-scale CIs, converting whichever scale is given."""
    ci = ppl.get("ci")
    if not ci or ci.get("low") is None or ci.get("high") is None:
        return None
    loss = float(ppl.get("loss", 0.0))
    ppl_value = float(ppl.get("perplexity", math.exp(loss)))
    estimate = float(ci.get("estimate", ppl_value))
    low = float(ci["low"])
    high = float(ci["high"])
    if abs(estimate - ppl_value) <= abs(estimate - loss):
        ppl_low, ppl_high = low, high
        loss_low = math.log(max(low, 1e-12))
        loss_high = math.log(max(high, 1e-12))
    else:
        ppl_low = math.exp(low)
        ppl_high = math.exp(high)
        loss_low, loss_high = low, high
    return {
        "confidence": float(ci.get("confidence", 0.95)),
        "ppl_low": min(ppl_low, ppl_high),
        "ppl_high": max(ppl_low, ppl_high),
        "loss_low": min(loss_low, loss_high),
        "loss_high": max(loss_low, loss_high),
        "n": ci.get("n"),
        "n_resamples": ci.get("n_resamples"),
    }


def _fmt_seed_value(metric: str, value) -> str:
    if metric == "accuracy":
        return _fmt_pct(_to_pct(value))
    if metric == "perplexity":
        return _fmt_ppl(value)
    if metric == "ece":
        return _fmt_ece(value)
    if metric == "judge_score":
        return _fmt_score(value)
    return _fmt_ece(value)


def _top_failure_categories(failures: dict, limit: int = 2) -> list[tuple[str, int]]:
    entries: list[tuple[str, int]] = []
    for key in ("name_task", "generation"):
        block = failures.get(key) or {}
        for cat in block.get("categories") or []:
            count = int(cat.get("count", 0))
            if count > 0:
                entries.append((str(cat.get("name", "unknown")), count))
    entries.sort(key=lambda item: (-item[1], item[0]))
    return entries[:limit]


def _verdict(results: dict) -> str:
    ppl = results.get("perplexity") or {}
    name_task = results.get("name_task") or {}
    generation = results.get("generation") or {}
    judge = results.get("judge") or {}
    calibration = results.get("calibration") or {}
    failures = results.get("failures") or {}
    seed_sweep = results.get("seed_sweep") or {}

    if "perplexity" in ppl and "loss" in ppl:
        ppl_ci = _perplexity_ci(ppl)
        if ppl_ci is not None:
            ppl_phrase = (
                f"perplexity {_fmt_ppl(ppl['perplexity'])} "
                f"({_fmt_confidence(ppl_ci['confidence'])} CI "
                f"{_fmt_ppl(ppl_ci['ppl_low'])}–{_fmt_ppl(ppl_ci['ppl_high'])})"
            )
        else:
            ppl_phrase = f"perplexity {_fmt_ppl(ppl['perplexity'])}"
    else:
        ppl_phrase = "perplexity not recorded"

    if "accuracy" in name_task:
        acc = float(name_task["accuracy"])
        acc_ci = name_task.get("accuracy_ci") or {}
        if acc_ci and acc_ci.get("low") is not None and acc_ci.get("high") is not None:
            acc_phrase = (
                f"name-extraction accuracy {_fmt_pct(_to_pct(acc))} "
                f"({_fmt_confidence(acc_ci.get('confidence', 0.95))} CI "
                f"{_fmt_pct(_to_pct(acc_ci['low']))}–"
                f"{_fmt_pct(_to_pct(acc_ci['high']))})"
            )
        else:
            acc_phrase = f"name-extraction accuracy {_fmt_pct(_to_pct(acc))}"
        baseline = name_task.get("majority_baseline_accuracy")
        if baseline is None:
            baseline = (name_task.get("task") or {}).get(
                "majority_baseline_accuracy"
            )
        if baseline is not None:
            acc_phrase += f" vs {_fmt_pct(_to_pct(baseline))} majority baseline"
    else:
        acc_phrase = "name-extraction accuracy not recorded"

    judge_score = generation.get("judge_score") or {}
    if "mean" in judge_score:
        mean = float(judge_score["mean"])
        ci = judge_score.get("ci") or {}
        backend = str(judge.get("backend", "unknown"))
        if ci and ci.get("low") is not None and ci.get("high") is not None:
            judge_phrase = (
                f"judge score {_fmt_score(mean)}/5.00 "
                f"({_fmt_confidence(ci.get('confidence', 0.95))} CI "
                f"{_fmt_score(ci['low'])}–{_fmt_score(ci['high'])}, "
                f"judge backend: {backend}"
            )
        else:
            judge_phrase = (
                f"judge score {_fmt_score(mean)}/5.00 (judge backend: {backend}"
            )
        if not judge.get("llm_available", False):
            judge_phrase += ", LLM judge unavailable — deterministic rubric fallback"
        judge_phrase += ")"
    else:
        judge_phrase = "judge score not recorded"

    next_token = calibration.get("next_token") or {}
    task_cal = calibration.get("task") or {}
    nt_ece = next_token.get("ece")
    task_ece = task_cal.get("ece")
    if nt_ece is not None or task_ece is not None:
        ece_parts = []
        if nt_ece is not None:
            ece_parts.append(f"next-token ECE {_fmt_ece(nt_ece)}")
        if task_ece is not None:
            ece_parts.append(f"task ECE {_fmt_ece(task_ece)}")
        eces = [float(v) for v in (nt_ece, task_ece) if v is not None]
        if max(eces) < ECE_TARGET:
            ece_target = "within the < 0.1 ECE target"
        else:
            ece_target = "missed the < 0.1 ECE target"
        ece_phrase = " and ".join(ece_parts) + f" — {ece_target}"
    else:
        ece_phrase = "calibration not recorded"

    top_failures = _top_failure_categories(failures, limit=2)
    if top_failures:
        failure_phrase = "top failures: " + ", ".join(
            f"{name} ({_fmt_int(count)})" for name, count in top_failures
        )
    else:
        failure_phrase = "no failure categories recorded"

    summary = seed_sweep.get("summary") or {}
    seed_parts = []
    for metric, label in (
        ("perplexity", "perplexity"),
        ("accuracy", "accuracy"),
        ("ece", "ECE"),
        ("judge_score", "judge score"),
    ):
        row = summary.get(metric) or {}
        if "mean" not in row:
            continue
        mean_text = _fmt_seed_value(metric, row["mean"])
        if "std" in row:
            seed_parts.append(
                f"{label} {mean_text} ± {_fmt_seed_value(metric, row['std'])}"
            )
        else:
            seed_parts.append(f"{label} {mean_text}")
    if seed_parts:
        n_seeds = len(
            seed_sweep.get("seeds") or seed_sweep.get("per_seed") or []
        )
        seed_phrase = f"seed sweep ({_fmt_int(n_seeds)} seeds): " + ", ".join(
            seed_parts
        )
    else:
        seed_phrase = "seed sweep not recorded"

    return (
        f"**Verdict:** {ppl_phrase}; {acc_phrase}; {judge_phrase}; "
        f"{ece_phrase}; {failure_phrase}; {seed_phrase}."
    )


def _perplexity_section(perplexity: dict | None) -> str:
    if not perplexity or "loss" not in perplexity:
        return "## Perplexity\n\n_No perplexity results recorded._"

    loss = float(perplexity["loss"])
    ppl = float(perplexity.get("perplexity", math.exp(loss)))
    ci = _perplexity_ci(perplexity)
    conf = _fmt_confidence(ci["confidence"]) if ci else "95%"
    n_tokens = perplexity.get("n_tokens")
    n_batches = perplexity.get("n_batches")
    batch_size = perplexity.get("batch_size")
    block_size = perplexity.get("block_size")

    resample_note = ""
    if ci and ci.get("n_resamples"):
        resample_note = f" with {_fmt_int(ci['n_resamples'])} resamples"
    method = (
        "**Method.** The base model is evaluated on held-out validation tokens "
        "from the cleaned TinyStories split in non-overlapping blocks of "
        f"{_fmt_int(block_size or 0)} tokens, batched as "
        f"{_fmt_int(batch_size or 0)} × {_fmt_int(block_size or 0)} tokens per "
        f"batch ({_fmt_int(n_batches or 0)} batches, "
        f"{_fmt_int(n_tokens or 0)} tokens total). Perplexity is "
        "`exp(mean cross-entropy loss)` in nats/token; the confidence interval "
        f"is a percentile bootstrap over per-batch losses{resample_note}."
    )

    if ci is not None:
        loss_ci = (
            f"{_fmt_loss(ci['loss_low'])}–{_fmt_loss(ci['loss_high'])}"
        )
        ppl_ci = f"{_fmt_ppl(ci['ppl_low'])}–{_fmt_ppl(ci['ppl_high'])}"
    else:
        loss_ci = "—"
        ppl_ci = "—"

    batches_text = "—"
    if n_batches is not None:
        if batch_size is not None and block_size is not None:
            batches_text = (
                f"{_fmt_int(n_batches)} "
                f"({_fmt_int(batch_size)} × {_fmt_int(block_size)})"
            )
        else:
            batches_text = _fmt_int(n_batches)

    table = "\n".join(
        [
            f"| Loss (nats/token) | {_fmt_loss(loss)} | {loss_ci} |",
            f"| Perplexity | {_fmt_ppl(ppl)} | {ppl_ci} |",
            f"| Tokens evaluated | {_fmt_int(n_tokens) if n_tokens is not None else '—'} | — |",
            f"| Batches | {batches_text} | — |",
        ]
    )
    return "\n\n".join(
        [
            "## Perplexity",
            method,
            f"| Metric | Value | {conf} CI |\n|---|---:|---:|\n" + table,
        ]
    )


def _name_task_section(name_task: dict | None) -> str:
    if not name_task or "accuracy" not in name_task:
        return "## Name-extraction task\n\n_No name-extraction results recorded._"

    task = name_task.get("task") or {}
    model = name_task.get("model") or {}
    acc = float(name_task["accuracy"])
    ci = name_task.get("accuracy_ci") or {}
    conf = _fmt_confidence(ci.get("confidence", 0.95))
    n_examples = name_task.get("n_examples", task.get("n_eval"))
    n_correct = name_task.get("n_correct")
    majority = name_task.get(
        "majority_baseline_accuracy", task.get("majority_baseline_accuracy")
    )
    baseline = name_task.get("baseline_accuracy")
    target_loss = name_task.get("target_loss")
    target_ppl = name_task.get("target_perplexity")

    question = str(
        task.get("question")
        or "Extract the character name from a short story prompt."
    )
    method = (
        "**Method.** "
        f"{question} "
        f"The task contains {_fmt_int(task.get('n_train', 0))} training and "
        f"{_fmt_int(task.get('n_eval', n_examples or 0))} evaluation examples "
        f"({_fmt_int(task.get('unique_eval_names', 0))} unique eval names). "
        "The model generates the answer greedily and the extracted name is "
        "compared by exact match; target loss and perplexity are computed on "
        "the answer tokens."
    )

    model_bits = []
    if model.get("kind"):
        model_bits.append(f"kind `{model['kind']}`")
    if model.get("adapter"):
        model_bits.append(f"adapter `{_path_text(model['adapter'])}`")
    if model.get("trainable_params") is not None:
        model_bits.append(
            f"{_fmt_int(model['trainable_params'])} trainable parameters"
        )
    model_line = "**Model:** " + ", ".join(model_bits) + "." if model_bits else ""

    if ci and ci.get("low") is not None and ci.get("high") is not None:
        ci_text = (
            f"{_fmt_pct(_to_pct(ci['low']))}–{_fmt_pct(_to_pct(ci['high']))}"
        )
    else:
        ci_text = "—"

    correct_text = (
        f"{_fmt_int(n_correct)} / {_fmt_int(n_examples)}"
        if n_correct is not None and n_examples is not None
        else "—"
    )
    rows = [
        f"| Accuracy | {_fmt_pct(_to_pct(acc))} |",
        f"| {conf} CI | {ci_text} |",
        f"| Correct / examples | {correct_text} |",
        f"| Target loss | {_fmt_loss(target_loss) if target_loss is not None else '—'} |",
        f"| Target perplexity | {_fmt_ppl(target_ppl) if target_ppl is not None else '—'} |",
        f"| Majority baseline accuracy | {_fmt_pct(_to_pct(majority)) if majority is not None else '—'} |",
        f"| Baseline accuracy | {_fmt_pct(_to_pct(baseline)) if baseline is not None else '—'} |",
        f"| Eval examples | {_fmt_int(n_examples) if n_examples is not None else '—'} |",
        f"| Train examples | {_fmt_int(task['n_train']) if task.get('n_train') is not None else '—'} |",
        f"| Unique eval names | {_fmt_int(task['unique_eval_names']) if task.get('unique_eval_names') is not None else '—'} |",
    ]

    parts = [
        "## Name-extraction task",
        method,
    ]
    if model_line:
        parts.append(model_line)
    parts.append("| Metric | Value |\n|---|---:|\n" + "\n".join(rows))
    if majority is not None:
        lift = _to_pct(acc) - _to_pct(majority)
        parts.append(
            f"**Lift over majority baseline:** {lift:+.1f} percentage points."
        )
    return "\n\n".join(parts)


def _generation_section(
    generation: dict | None, judge: dict | None
) -> str:
    judge = judge or {}
    if not generation:
        return "## Generation and LLM judge\n\n_No generation results recorded._"

    records = generation.get("records") or []
    n_prompts = generation.get("n_prompts", len(records))
    seeds = generation.get("sampling_seeds") or []
    max_new = generation.get("max_new_tokens")
    temperature = generation.get("temperature")
    top_k = generation.get("top_k")
    top_p = generation.get("top_p")

    sampling_bits = []
    if max_new is not None:
        sampling_bits.append(f"up to {_fmt_int(max_new)} new tokens")
    if temperature is not None:
        sampling_bits.append(f"temperature {float(temperature):.2f}")
    if top_k is not None:
        sampling_bits.append(f"top-k {_fmt_int(top_k)}")
    if top_p is not None:
        sampling_bits.append(f"top-p {float(top_p):.2f}")
    seeds_text = (
        ", ".join(str(int(seed)) for seed in seeds) if seeds else "—"
    )
    method = (
        "**Method.** "
        f"{_fmt_int(n_prompts)} prompts were continued with sampling "
        f"({', '.join(sampling_bits) if sampling_bits else 'default settings'}) "
        f"using sampling seeds [{seeds_text}]. Each continuation is scored 1–5 "
        "by a judge on several quality dimensions; the judge score is the mean "
        "across all judged generations and dimensions, with a bootstrap "
        "confidence interval over generations."
    )

    backend = str(judge.get("backend", "unknown"))
    if judge.get("llm_available"):
        model_name = judge.get("model") or "unspecified"
        judge_note = (
            f"**Judge backend:** `{backend}` (model `{model_name}`), "
            f"{_fmt_int(judge.get('n_judged', len(records)))} generations judged."
        )
    else:
        note = str(
            judge.get("llm_note") or "no LLM judge backend was configured"
        ).rstrip(".")
        judge_note = (
            f"**Judge backend:** deterministic rubric (`{backend}`) — the LLM "
            f"judge was unavailable: {note}. Scores come from the deterministic "
            "rubric fallback rather than an LLM judge."
        )

    judge_score = generation.get("judge_score") or {}
    score_line = ""
    if "mean" in judge_score:
        mean = float(judge_score["mean"])
        ci = judge_score.get("ci") or {}
        if ci and ci.get("low") is not None and ci.get("high") is not None:
            conf = _fmt_confidence(ci.get("confidence", 0.95))
            score_line = (
                f"**Judge score:** {_fmt_score(mean)} / 5.00 "
                f"({conf} CI {_fmt_score(ci['low'])}–{_fmt_score(ci['high'])}, "
                f"n = {_fmt_int(ci.get('n', len(records)))}, "
                f"{_fmt_int(ci.get('n_resamples', 0))} bootstrap resamples)."
            )
        else:
            score_line = f"**Judge score:** {_fmt_score(mean)} / 5.00."

    dim_means = generation.get("dimension_means") or {}
    if dim_means:
        dim_rows = [
            f"| {name} | {_fmt_score(value)} |"
            for name, value in dim_means.items()
        ]
        dim_table = (
            "**Dimension means.**\n\n"
            "| Dimension | Mean score |\n|---|---:|\n" + "\n".join(dim_rows)
        )
    else:
        dim_table = "_No dimension means recorded._"

    sample_rows = []
    for record in records[:MAX_GENERATION_SAMPLES]:
        judge_record = record.get("judge") or {}
        score = judge_record.get("score")
        score_text = _fmt_score(score) if score is not None else "—"
        sample_rows.append(
            f"| {_table_text(record.get('prompt', ''), PROMPT_LIMIT)} | "
            f"{_table_text(record.get('continuation', ''), CONTINUATION_LIMIT)} | "
            f"{score_text} | "
            f"{_table_text(judge_record.get('rationale', ''), RATIONALE_LIMIT)} |"
        )
    if sample_rows:
        samples_table = (
            "| Prompt | Continuation | Score | Rationale |\n"
            "|---|---|---:|---|\n" + "\n".join(sample_rows)
        )
        if len(records) > MAX_GENERATION_SAMPLES:
            samples_table += (
                f"\n\n_Showing first {MAX_GENERATION_SAMPLES} of "
                f"{len(records)} generations._"
            )
    else:
        samples_table = "_No generation samples recorded._"

    parts = [
        "## Generation and LLM judge",
        method,
        judge_note,
    ]
    if score_line:
        parts.append(score_line)
    parts.extend([dim_table, "**Sample generations.**\n\n" + samples_table])
    return "\n\n".join(parts)


def _calibration_section(
    calibration: dict | None,
    chart_link: str | None,
    charts_disabled: bool,
) -> str:
    calibration = calibration or {}
    next_token = calibration.get("next_token") or {}
    task = calibration.get("task") or {}
    if not next_token and not task:
        return "## Calibration\n\n_No calibration results recorded._"

    def _metric_rows(block: dict, kind: str) -> str:
        rows = []
        if "ece" in block:
            rows.append(f"| ECE | {_fmt_ece(block['ece'])} |")
        if "mce" in block:
            rows.append(f"| MCE | {_fmt_ece(block['mce'])} |")
        if "mean_confidence" in block:
            rows.append(
                f"| Mean confidence | {_fmt_ece(block['mean_confidence'])} |"
            )
        if kind == "next_token":
            if "top1_accuracy" in block:
                rows.append(
                    f"| Top-1 accuracy | {_fmt_ece(block['top1_accuracy'])} |"
                )
            if "nll" in block:
                rows.append(f"| NLL | {_fmt_loss(block['nll'])} |")
            if "n_tokens" in block:
                rows.append(f"| Tokens | {_fmt_int(block['n_tokens'])} |")
        else:
            if "accuracy" in block:
                rows.append(f"| Accuracy | {_fmt_ece(block['accuracy'])} |")
            if "n" in block:
                rows.append(f"| Examples | {_fmt_int(block['n'])} |")
        if "n_bins" in block:
            rows.append(f"| Bins | {_fmt_int(block['n_bins'])} |")
        if not rows:
            return "| _(no metrics recorded)_ | — |"
        return "\n".join(rows)

    def _bin_table(block: dict) -> str:
        bins = block.get("bins") or []
        if not bins:
            return "_No reliability bins recorded._"
        rows = []
        for idx, entry in enumerate(bins, start=1):
            lo = float(entry.get("lo", 0.0))
            hi = float(entry.get("hi", 0.0))
            count = entry.get("count", 0)
            acc = entry.get("accuracy")
            conf = entry.get("confidence")
            gap = entry.get("gap")
            if gap is None and acc is not None and conf is not None:
                gap = float(acc) - float(conf)
            rows.append(
                f"| {idx} | {lo:.2f}–{hi:.2f} | {_fmt_int(count)} | "
                f"{_fmt_ece(acc) if acc is not None else '—'} | "
                f"{_fmt_ece(conf) if conf is not None else '—'} | "
                f"{_fmt_signed(gap) if gap is not None else '—'} |"
            )
        return (
            "| Bin | Confidence range | Count | Accuracy | Confidence | Gap |\n"
            "|---:|---:|---:|---:|---:|---:|\n" + "\n".join(rows)
        )

    parts = ["## Calibration"]
    if next_token:
        parts.append(
            "**Next-token calibration.**\n\n"
            "| Metric | Value |\n|---|---:|\n"
            + _metric_rows(next_token, "next_token")
        )
        parts.append(
            "**Next-token reliability bins.**\n\n" + _bin_table(next_token)
        )
    else:
        parts.append("_No next-token calibration recorded._")
    if task:
        parts.append(
            "**Task calibration.**\n\n"
            "| Metric | Value |\n|---|---:|\n"
            + _metric_rows(task, "task")
        )
        parts.append("**Task reliability bins.**\n\n" + _bin_table(task))
    else:
        parts.append("_No task calibration recorded._")

    if chart_link is not None:
        chart_block = f"![Calibration reliability diagram]({chart_link})"
    elif charts_disabled:
        chart_block = ""
    else:
        chart_block = "_Chart skipped: calibration chart data unavailable._"
    if chart_block:
        parts.append(chart_block)
    return "\n\n".join(parts)


def _format_example(example) -> str:
    if example is None:
        return "—"
    if isinstance(example, str):
        return _table_text(example, EXAMPLE_LIMIT)
    if isinstance(example, dict):
        prompt = example.get("prompt")
        answer = example.get("answer")
        prediction = example.get("prediction")
        continuation = example.get("continuation")
        if prompt is not None and answer is not None:
            text = f"prompt: {prompt} → answer: {answer}"
            if prediction is not None:
                text += f" (predicted: {prediction})"
            return _table_text(text, EXAMPLE_LIMIT)
        if prompt is not None and continuation is not None:
            return _table_text(f"prompt: {prompt} → {continuation}", EXAMPLE_LIMIT)
        parts = [f"{key}={value}" for key, value in list(example.items())[:4]]
        return _table_text("; ".join(parts), EXAMPLE_LIMIT)
    return _table_text(str(example), EXAMPLE_LIMIT)


def _failures_section(
    failures: dict | None,
    chart_link: str | None,
    charts_disabled: bool,
) -> str:
    failures = failures or {}
    name_fail = failures.get("name_task") or {}
    gen_fail = failures.get("generation") or {}
    combined = failures.get("combined") or {}
    if not name_fail and not gen_fail and not combined:
        return "## Failure taxonomy\n\n_No failure taxonomy recorded._"

    summary_bits = []
    for label, block in (
        ("Name task", name_fail),
        ("Generation", gen_fail),
        ("Combined", combined),
    ):
        if block and "failures" in block:
            total = block.get("total", 0)
            n_fail = block.get("failures", 0)
            rate = block.get("failure_rate")
            if rate is None:
                rate = _safe_ratio(n_fail, total)
            summary_bits.append(
                f"{label}: {_fmt_int(n_fail)} / {_fmt_int(total)} failures "
                f"({_fmt_pct(_to_pct(rate))})"
            )
    summary_line = (
        "**Failure rates:** " + "; ".join(summary_bits) + "."
        if summary_bits
        else ""
    )

    def _category_table(block: dict) -> str:
        categories = block.get("categories") or []
        if not categories:
            return "_No failure categories recorded._"
        rows = []
        for cat in categories:
            count = cat.get("count", 0)
            rate = cat.get("rate")
            if rate is None:
                rate = _safe_ratio(count, block.get("total", 0))
            examples = cat.get("examples") or []
            example_text = _format_example(examples[0]) if examples else "—"
            rows.append(
                f"| {cat.get('name', 'unknown')} | {_fmt_int(count)} | "
                f"{_fmt_pct(_to_pct(rate))} | {example_text} |"
            )
        return (
            "| Category | Count | Rate | Example |\n"
            "|---|---:|---:|---|\n" + "\n".join(rows)
        )

    parts = ["## Failure taxonomy"]
    if summary_line:
        parts.append(summary_line)
    parts.append(
        "**How categories are assigned.** Name-task failures are classified "
        "deterministically from the prediction (empty, repetition, partial "
        "match, truncation, non-name output, wrong name). Generation failures "
        "are heuristic flags: `truncated` means the continuation stopped "
        "mid-sentence at the token budget, `off_topic` means it shares no "
        "content word with the prompt, `repetition` flags repeated n-grams, "
        "and `low_judge_score`/`incoherent` reflect the judge score and "
        "surface-form heuristics. A generation can be flagged while still "
        "scoring reasonably on the rubric."
    )
    if name_fail:
        parts.append(
            "**Name-task failures.**\n\n" + _category_table(name_fail)
        )
    else:
        parts.append("_No name-task failure categories recorded._")
    if gen_fail:
        parts.append(
            "**Generation failures.**\n\n" + _category_table(gen_fail)
        )
    else:
        parts.append("_No generation failure categories recorded._")

    if chart_link is not None:
        chart_block = f"![Failure taxonomy category counts]({chart_link})"
    elif charts_disabled:
        chart_block = ""
    else:
        chart_block = "_Chart skipped: failure taxonomy chart data unavailable._"
    if chart_block:
        parts.append(chart_block)
    return "\n\n".join(parts)


def _seed_sweep_section(
    seed_sweep: dict | None,
    chart_link: str | None,
    charts_disabled: bool,
) -> str:
    seed_sweep = seed_sweep or {}
    per_seed = seed_sweep.get("per_seed") or []
    summary = seed_sweep.get("summary") or {}
    if not per_seed and not summary:
        return "## Seed variance\n\n_No seed sweep recorded._"

    seeds = seed_sweep.get("seeds") or [
        row.get("seed") for row in per_seed if row.get("seed") is not None
    ]
    max_steps = seed_sweep.get("max_steps")
    seeds_text = (
        ", ".join(str(int(seed)) for seed in seeds if seed is not None)
        if seeds
        else "—"
    )
    steps_text = (
        f" for up to {_fmt_int(max_steps)} training steps each"
        if max_steps is not None
        else ""
    )
    method = (
        "**Method.** The same eval suite was run on checkpoints trained from "
        f"{_fmt_int(len(seeds))} seeds ({seeds_text}){steps_text}. The table "
        "reports per-seed metrics and the mean, standard deviation, and 95% "
        "confidence interval across seeds."
    )

    per_seed_rows = []
    for row in per_seed:
        ckpt = row.get("checkpoint")
        ckpt_text = f"`{_path_text(ckpt)}`" if ckpt else "—"
        per_seed_rows.append(
            f"| {_fmt_int(row.get('seed', 0))} | {ckpt_text} | "
            f"{_fmt_ppl(row['perplexity']) if row.get('perplexity') is not None else '—'} | "
            f"{_fmt_pct(_to_pct(row['accuracy'])) if row.get('accuracy') is not None else '—'} | "
            f"{_fmt_ece(row['ece']) if row.get('ece') is not None else '—'} | "
            f"{_fmt_score(row['judge_score']) if row.get('judge_score') is not None else '—'} |"
        )
    per_seed_table = (
        "\n".join(per_seed_rows)
        if per_seed_rows
        else "| _(no per-seed rows recorded)_ | — | — | — | — | — |"
    )

    summary_rows = []
    for metric, label in (
        ("perplexity", "Perplexity"),
        ("accuracy", "Accuracy"),
        ("ece", "ECE"),
        ("judge_score", "Judge score"),
    ):
        row = summary.get(metric) or {}
        if "mean" not in row:
            continue
        mean_text = _fmt_seed_value(metric, row["mean"])
        std_text = (
            _fmt_seed_value(metric, row["std"]) if "std" in row else "—"
        )
        if row.get("ci_low") is not None and row.get("ci_high") is not None:
            ci_text = (
                f"{_fmt_seed_value(metric, row['ci_low'])}–"
                f"{_fmt_seed_value(metric, row['ci_high'])}"
            )
        else:
            ci_text = "—"
        n_text = (
            _fmt_int(row["n"]) if row.get("n") is not None else _fmt_int(len(per_seed))
        )
        summary_rows.append(
            f"| {label} | {mean_text} | {std_text} | {ci_text} | {n_text} |"
        )
    summary_table = (
        "\n".join(summary_rows)
        if summary_rows
        else "| _(no summary recorded)_ | — | — | — | — |"
    )

    parts = [
        "## Seed variance",
        method,
        "**Per-seed metrics.**\n\n"
        "| Seed | Checkpoint | Perplexity | Accuracy | ECE | Judge score |\n"
        "|---:|---|---:|---:|---:|---:|\n" + per_seed_table,
        "**Across-seed summary.**\n\n"
        "| Metric | Mean | Std | 95% CI | N |\n"
        "|---|---:|---:|---:|---:|\n" + summary_table,
    ]
    if chart_link is not None:
        chart_block = f"![Seed variance across seeds]({chart_link})"
    elif charts_disabled:
        chart_block = ""
    else:
        chart_block = "_Chart skipped: seed sweep chart data unavailable._"
    if chart_block:
        parts.append(chart_block)
    return "\n\n".join(parts)


def _caveats_section(results: dict) -> str:
    cfg = results.get("config") or {}
    name_task = results.get("name_task") or {}
    generation = results.get("generation") or {}
    judge = results.get("judge") or {}
    calibration = results.get("calibration") or {}
    seed_sweep = results.get("seed_sweep") or {}

    bullets: list[str] = []

    next_token = calibration.get("next_token") or {}
    task_cal = calibration.get("task") or {}
    missed = []
    if next_token.get("ece") is not None and float(next_token["ece"]) >= ECE_TARGET:
        missed.append(f"next-token ECE {_fmt_ece(next_token['ece'])}")
    if task_cal.get("ece") is not None and float(task_cal["ece"]) >= ECE_TARGET:
        missed.append(f"task ECE {_fmt_ece(task_cal['ece'])}")
    if missed:
        bullets.append(
            "**Calibration missed the < 0.1 ECE target:** "
            + ", ".join(missed)
            + f" (target < {ECE_TARGET:g})."
        )

    if judge and not judge.get("llm_available", False):
        note = str(
            judge.get("llm_note") or "no LLM judge backend was configured"
        ).rstrip(".")
        bullets.append(
            "**LLM judge unavailable:** "
            f"{note}. Generation scores come from the deterministic rubric "
            f"judge (`{judge.get('backend', 'unknown')}`), which is reproducible "
            "but does not capture semantic quality as well as an LLM judge."
        )

    n_eval = name_task.get("n_examples", (name_task.get("task") or {}).get("n_eval"))
    n_prompts = generation.get("n_prompts")
    sample_bits = []
    if n_eval is not None:
        sample_bits.append(f"{_fmt_int(n_eval)} name-task examples")
    if n_prompts is not None:
        sample_bits.append(f"{_fmt_int(n_prompts)} generation prompts")
    if next_token.get("n_tokens") is not None:
        sample_bits.append(
            f"{_fmt_int(next_token['n_tokens'])} next-token predictions"
        )
    if sample_bits:
        bullets.append(
            "**Small sample sizes:** metrics are estimated from "
            + ", ".join(sample_bits)
            + "; bootstrap confidence intervals are correspondingly wide and "
            "do not capture training-seed variance."
        )
    else:
        bullets.append(
            "**Small sample sizes:** the eval suite uses small held-out sets, so "
            "bootstrap confidence intervals are wide and do not capture "
            "training-seed variance."
        )

    if seed_sweep:
        seeds = seed_sweep.get("seeds") or []
        n_seeds = len(seeds) or len(seed_sweep.get("per_seed") or [])
        max_steps = seed_sweep.get("max_steps")
        steps_text = (
            f" for at most {_fmt_int(max_steps)} training steps"
            if max_steps is not None
            else ""
        )
        bullets.append(
            f"**Seed sweep budget:** {_fmt_int(n_seeds)} seed(s) were trained"
            f"{steps_text} each, so seed variance reflects short runs rather "
            "than fully converged models."
        )
    else:
        bullets.append(
            "**Seed sweep budget:** no seed sweep was recorded, so variance "
            "across training seeds is not measured."
        )

    params = int(cfg.get("params", 0))
    params_text = (
        f"({_fmt_int(params)} parameters, ~940k)"
        if params > 0
        else "(~940k parameters)"
    )
    bullets.append(
        f"**Tiny model:** the evaluated model is tiny {params_text}, so "
        "absolute quality, calibration, and failure modes may not transfer to "
        "larger models."
    )
    bullets.append(
        "**Single dataset:** all evals use cleaned TinyStories and one "
        "synthetic name-extraction task, so results may not generalize to "
        "other domains or task formats."
    )
    return "## What failed / caveats\n\n" + "\n".join(f"- {b}" for b in bullets)


def _next_steps_section(results: dict) -> str:
    calibration = results.get("calibration") or {}
    judge = results.get("judge") or {}
    next_token = calibration.get("next_token") or {}
    task_cal = calibration.get("task") or {}
    eces = [
        float(block["ece"])
        for block in (next_token, task_cal)
        if block.get("ece") is not None
    ]
    missed = bool(eces) and max(eces) >= ECE_TARGET
    bullets = [
        (
            "**Improve calibration:** apply temperature scaling on the "
            "validation split (or train longer) to pull ECE below 0.1."
            if missed
            else "**Keep calibration honest:** re-measure ECE on harder tasks "
            "and after any fine-tuning, and try temperature scaling if it "
            "drifts above 0.1."
        ),
        (
            "**Add an LLM judge:** wire up an LLM judge backend and measure its "
            "agreement with the deterministic rubric so generation quality is "
            "scored semantically as well as mechanically."
            if not judge.get("llm_available", False)
            else "**Cross-check the LLM judge:** compare judge scores against "
            "human ratings and the deterministic rubric to bound judge bias."
        ),
        (
            "**More seeds and longer runs:** expand the seed sweep to more "
            "seeds and full training budgets to tighten the variance estimates."
        ),
        (
            "**Harder and broader evals:** add tasks beyond name extraction "
            "(story continuation, multiple-choice, arithmetic) and evaluate on "
            "held-out TinyStories splits with longer contexts."
        ),
        (
            "**Scale up:** repeat the eval suite on a larger checkpoint to see "
            "whether accuracy, calibration, and failure modes improve with scale."
        ),
    ]
    return "## Next steps\n\n" + "\n".join(f"- {b}" for b in bullets)


def _render_calibration_chart(calibration: dict, chart_path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    calibration = calibration or {}
    series = []
    for key, label, color, marker in (
        ("next_token", "Next-token", "tab:blue", "o"),
        ("task", "Task", "tab:orange", "s"),
    ):
        block = calibration.get(key) or {}
        points = []
        for entry in block.get("bins") or []:
            count = int(entry.get("count", 0))
            if count <= 0:
                continue
            conf = entry.get("confidence")
            acc = entry.get("accuracy")
            if conf is None or acc is None:
                continue
            points.append((float(conf), float(acc), count))
        if points:
            series.append((label, color, marker, points, block.get("ece")))
    if not series:
        return False

    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        linewidth=1,
        label="Perfect calibration",
    )
    for label, color, marker, points, ece in series:
        plotted = [point for point in points if point[2] >= 5] or points
        xs = [point[0] for point in plotted]
        ys = [point[1] for point in plotted]
        ece_text = f" (ECE {_fmt_ece(ece)})" if ece is not None else ""
        thin_note = " (bins n≥5)" if len(plotted) < len(points) else ""
        ax.plot(
            xs,
            ys,
            marker=marker,
            color=color,
            linewidth=1.5,
            markersize=6,
            label=f"{label}{ece_text}{thin_note}",
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title("Calibration: reliability diagram")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    lines = [
        f"{label} ECE: {_fmt_ece(ece)}"
        for label, _, _, _, ece in series
        if ece is not None
    ]
    if lines:
        ax.text(
            0.97,
            0.05,
            "\n".join(lines),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=9,
            bbox=dict(
                boxstyle="round,pad=0.3",
                facecolor="white",
                edgecolor="gray",
                alpha=0.85,
            ),
        )
    fig.tight_layout()
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    return True


def _render_failures_chart(failures: dict, chart_path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except ImportError:
        return False

    failures = failures or {}
    entries: list[tuple[str, int, str, str]] = []
    for key, label, color in (
        ("name_task", "Name task", "tab:blue"),
        ("generation", "Generation", "tab:orange"),
    ):
        block = failures.get(key) or {}
        for cat in block.get("categories") or []:
            count = int(cat.get("count", 0))
            if count <= 0:
                continue
            entries.append(
                (str(cat.get("name", "unknown")), count, label, color)
            )
    if not entries:
        return False

    entries.sort(key=lambda item: (item[1], item[0]))
    name_counts = Counter(name for name, _, _, _ in entries)
    labels = [
        name if name_counts[name] == 1 else f"{task}: {name}"
        for name, _, task, _ in entries
    ]
    counts = [count for _, count, _, _ in entries]
    colors = [color for _, _, _, color in entries]

    fig, ax = plt.subplots(
        figsize=(7.0, max(3.0, 0.45 * len(entries) + 1.2))
    )
    y = list(range(len(entries)))
    bars = ax.barh(y, counts, color=colors)
    for bar, count in zip(bars, counts):
        ax.text(
            count,
            bar.get_y() + bar.get_height() / 2,
            f" {count}",
            va="center",
            fontsize=8,
        )
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Failure count")
    ax.set_title("Failure taxonomy: category counts")
    ax.grid(True, axis="x", alpha=0.3)
    present: list[tuple[str, str]] = []
    for _, _, task, color in entries:
        if task not in [item[0] for item in present]:
            present.append((task, color))
    handles = [Patch(color=color, label=task) for task, color in present]
    ax.legend(handles=handles, fontsize=8, loc="lower right")
    ax.set_xlim(0, max(counts) * 1.18 if counts else 1.0)
    fig.tight_layout()
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    return True


def _render_seeds_chart(seed_sweep: dict, chart_path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import PercentFormatter
    except ImportError:
        return False

    seed_sweep = seed_sweep or {}
    per_seed = seed_sweep.get("per_seed") or []
    summary = seed_sweep.get("summary") or {}
    if not per_seed:
        return False

    metric_specs = [
        ("perplexity", "Perplexity"),
        ("accuracy", "Accuracy"),
        ("ece", "ECE"),
        ("judge_score", "Judge score"),
    ]
    available = []
    for key, label in metric_specs:
        if any(row.get(key) is not None for row in per_seed):
            available.append((key, label))
    if not available:
        return False

    n = len(available)
    if n == 1:
        fig, axes = plt.subplots(1, 1, figsize=(6.0, 4.0))
        axes = [axes]
    elif n == 2:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
        axes = list(axes)
    else:
        rows = (n + 1) // 2
        fig, axes = plt.subplots(rows, 2, figsize=(10.5, 3.6 * rows))
        axes = list(axes.flat)

    seeds = [
        row.get("seed", idx) for idx, row in enumerate(per_seed)
    ]
    x = list(range(len(per_seed)))
    for ax, (key, label) in zip(axes, available):
        values = [row.get(key) for row in per_seed]
        xs = [i for i, value in zip(x, values) if value is not None]
        ys = [float(value) for value in values if value is not None]
        ax.scatter(xs, ys, color="tab:blue", zorder=4, s=45, label="per-seed")
        row_summary = summary.get(key) or {}
        if "mean" in row_summary:
            mean = float(row_summary["mean"])
            ax.axhline(
                mean,
                color="tab:red",
                linestyle="--",
                linewidth=1.2,
                label=f"mean {_fmt_seed_value(key, mean)}",
            )
            if (
                row_summary.get("ci_low") is not None
                and row_summary.get("ci_high") is not None
            ):
                ax.axhspan(
                    float(row_summary["ci_low"]),
                    float(row_summary["ci_high"]),
                    color="tab:red",
                    alpha=0.12,
                    label="95% CI",
                )
        ax.set_xticks(x)
        ax.set_xticklabels([str(seed) for seed in seeds], fontsize=8)
        ax.set_xlabel("Seed")
        ax.set_ylabel(label)
        ax.set_title(f"{label} by seed")
        ax.grid(True, alpha=0.3)
        if key == "accuracy" and ys and max(ys) <= 1.0:
            ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.legend(fontsize=7, loc="best")
    for ax in axes[len(available):]:
        ax.set_visible(False)
    fig.suptitle(f"Seed variance across {len(per_seed)} seeds", fontsize=11)
    fig.tight_layout()
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    return True


def _build_report(
    results_path: str | Path = DEFAULT_RESULTS,
    out_path: str | Path = DEFAULT_OUT,
    chart_dir: str | Path = DEFAULT_CHART_DIR,
    render_charts: bool = True,
) -> tuple[str, dict[str, bool]]:
    results = _load_json(results_path, PRODUCER)

    out_path = Path(out_path)
    chart_dir = Path(chart_dir)

    chart_paths = {
        key: chart_dir / filename for key, filename in CHART_FILES.items()
    }
    if render_charts:
        written = {
            "calibration": _render_calibration_chart(
                results.get("calibration") or {},
                chart_paths["calibration"],
            ),
            "failures": _render_failures_chart(
                results.get("failures") or {}, chart_paths["failures"]
            ),
            "seeds": _render_seeds_chart(
                results.get("seed_sweep") or {}, chart_paths["seeds"]
            ),
        }
    else:
        written = {key: False for key in chart_paths}
    charts_disabled = not any(written.values())
    links = {
        key: (
            _relative_chart_link(chart_paths[key], out_path)
            if written[key]
            else None
        )
        for key in chart_paths
    }

    sections = [
        "# Phase 5 — Evals: measuring what the model can and can't do",
        _verdict(results),
    ]
    if not render_charts:
        sections.append("_Charts disabled (`--no-charts`)._")
    elif charts_disabled:
        sections.append(
            "_Charts skipped: matplotlib is unavailable or chart data is "
            "missing, so the three Phase 5 charts were not rendered._"
        )
    sections.extend(
        [
            _perplexity_section(results.get("perplexity")),
            _name_task_section(results.get("name_task")),
            _generation_section(
                results.get("generation"), results.get("judge")
            ),
            _calibration_section(
                results.get("calibration"),
                links["calibration"],
                charts_disabled,
            ),
            _failures_section(
                results.get("failures"), links["failures"], charts_disabled
            ),
            _seed_sweep_section(
                results.get("seed_sweep"), links["seeds"], charts_disabled
            ),
            _caveats_section(results),
            _next_steps_section(results),
        ]
    )
    markdown = (
        "\n\n".join(section.strip() for section in sections if section.strip())
        + "\n"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")
    return markdown, written


def build_report(
    results_path: str | Path = DEFAULT_RESULTS,
    out_path: str | Path = DEFAULT_OUT,
    chart_dir: str | Path = DEFAULT_CHART_DIR,
) -> str:
    """Render the Phase 5 eval report, write it to ``out_path``, and return the markdown."""
    markdown, _ = _build_report(
        results_path=results_path,
        out_path=out_path,
        chart_dir=chart_dir,
    )
    return markdown


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render the Phase 5 evaluation report."
    )
    parser.add_argument(
        "--results",
        default=DEFAULT_RESULTS,
        help=f"phase 5 results JSON (default: {DEFAULT_RESULTS})",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT,
        help=f"markdown output path (default: {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--chart-dir",
        default=DEFAULT_CHART_DIR,
        help=f"directory for chart PNGs (default: {DEFAULT_CHART_DIR})",
    )
    parser.add_argument(
        "--no-charts",
        action="store_true",
        help="skip chart rendering and chart links",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        _, written = _build_report(
            results_path=args.results,
            out_path=args.out,
            chart_dir=args.chart_dir,
            render_charts=not args.no_charts,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    print(f"Wrote report: {args.out}")
    chart_dir = Path(args.chart_dir)
    for key, filename in CHART_FILES.items():
        path = chart_dir / filename
        if written[key]:
            print(f"Wrote chart: {path}")
        elif args.no_charts:
            print(f"Skipped chart (--no-charts): {path}")
        else:
            print(
                "Skipped chart (matplotlib unavailable or chart data missing): "
                f"{path}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
