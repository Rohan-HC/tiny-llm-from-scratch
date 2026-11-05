"""Render the Phase 3 scaling-law and LoRA fine-tuning report."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

DEFAULT_SCALING_RESULTS = "reports/phase3_scaling_results.json"
DEFAULT_LORA_RESULTS = "reports/phase3_lora_results.json"
DEFAULT_OUT = "reports/phase3.md"
DEFAULT_SCALING_CHART = "reports/phase3_scaling.png"
DEFAULT_LORA_CHART = "reports/phase3_lora.png"

SCALING_PRODUCER = "python -m tiny_llm.scaling"
LORA_PRODUCER = "python -m tiny_llm.finetune"


def _load_json(path: str | Path, producer: str) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"missing input file: {path} (generate it with `{producer}`)"
        )
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _fmt_int(value: float | int) -> str:
    return f"{int(value):,}"


def _fmt(value: float, digits: int) -> str:
    return f"{float(value):.{digits}f}"


def _fmt_signed(value: float, digits: int) -> str:
    return f"{float(value):+.{digits}f}"


def _fmt_coefficient(value: float) -> str:
    value = float(value)
    if value == 0.0 or abs(value) >= 1e-4:
        return f"{value:.4f}"
    return f"{value:.4e}"


def _fmt_param(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _to_pct(value: float) -> float:
    value = float(value)
    if 0.0 <= value <= 1.0:
        return value * 100.0
    return value


def _path_text(value) -> str:
    return str(value).replace("\\", "/")


def _md_cell(value) -> str:
    text = str(value).replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\n", "\\n")
    return text.replace("|", "\\|")


def _truncate_prompt(prompt: str, limit: int = 100) -> str:
    text = str(prompt).replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\n", "\\n")
    if len(text) > limit:
        text = text[: limit - 3] + "..."
    return text.replace("|", "\\|")


def _verdict(scaling: dict, lora: dict) -> str:
    fit = scaling["fit"]
    pred = scaling["prediction"]
    r2 = float(fit["r_squared"])
    alpha = float(fit["alpha"])
    rel = float(pred["rel_error_pct"])
    hit = bool(pred.get("within_5pct", rel <= 5.0))
    target = pred["target"]
    if hit:
        scaling_phrase = (
            f"scaling fit R² = {r2:.4f} with alpha = {alpha:.3f}; the held-out "
            f"`{target}` model hit the 5% prediction target (relative error "
            f"{rel:.2f}%)"
        )
    else:
        scaling_phrase = (
            f"scaling fit R² = {r2:.4f} with alpha = {alpha:.3f}; the held-out "
            f"`{target}` model missed the 5% prediction target (relative error "
            f"{rel:.2f}%)"
        )

    base_pct = _to_pct(lora["baseline"]["accuracy"])
    lora_pct = _to_pct(lora["lora"]["accuracy"])
    maj_pct = _to_pct(lora["task"]["majority_baseline_accuracy"])
    gain = lora_pct - base_pct
    if lora_pct > base_pct:
        beat_phrase = "beat the prompt-only baseline"
    elif lora_pct < base_pct:
        beat_phrase = "did not beat the prompt-only baseline"
    else:
        beat_phrase = "tied the prompt-only baseline"
    if lora_pct > maj_pct:
        maj_phrase = "above the majority baseline"
    elif lora_pct < maj_pct:
        maj_phrase = "below the majority baseline"
    else:
        maj_phrase = "equal to the majority baseline"
    lora_phrase = (
        f"LoRA reached {lora_pct:.1f}% accuracy vs {base_pct:.1f}% for the "
        f"prompt-only baseline ({gain:+.1f} pp) and {maj_pct:.1f}% for the "
        f"majority baseline — {beat_phrase}, {maj_phrase}"
    )
    return f"**Verdict:** {scaling_phrase}. {lora_phrase}."


def _scaling_section(scaling: dict, chart_link: str | None) -> str:
    cfg = scaling["config"]
    runs = scaling["runs"]
    fit = scaling["fit"]
    pred = scaling["prediction"]
    refit = scaling["refit_all"]

    fit_runs = [run for run in runs if run.get("fit")]
    held_runs = [run for run in runs if not run.get("fit")]
    fit_names = list(fit.get("fit_sizes") or [run["name"] for run in fit_runs])
    fit_names_text = ", ".join(f"`{name}`" for name in fit_names)
    n_fit = len(fit_runs)
    n_held = len(held_runs)
    if n_held == 1:
        held_text = (
            f"one larger held-out size (`{pred['target']}`, "
            f"{_fmt_int(pred['params'])} params)"
        )
    else:
        held_names = ", ".join(f"`{run['name']}`" for run in held_runs)
        held_text = f"{n_held} held-out sizes ({held_names})"

    method = (
        f"**Method.** {n_fit} model sizes ({fit_names_text}) were trained to a "
        f"fixed token budget of {_fmt_int(cfg['tokens_seen'])} tokens each on "
        f"`{_path_text(cfg['data_dir'])}` (base config "
        f"`{_path_text(cfg['base_config'])}`, block size {cfg['block_size']}, "
        f"batch size {cfg['batch_size']} × {cfg['grad_accum_steps']} grad-accum "
        f"steps, {_fmt_int(cfg['max_steps'])} steps, seed {cfg['seed']}, vocab "
        f"{_fmt_int(cfg['vocab_size'])}). "
        f"{held_text[0].upper() + held_text[1:]} was trained under the same "
        f"budget and excluded from the fit. The scaling law `{fit['formula']}` "
        f"was fit by grid search over alpha with linear least squares for A and E "
        f"on the {n_fit} fit sizes; the fitted law then predicted the held-out "
        f"size's final validation loss."
    )

    run_rows = []
    for run in runs:
        name = str(run["name"])
        if not run.get("fit"):
            name = f"{name} (held-out)"
        run_rows.append(
            f"| {name} | {run['n_layer']} | {run['n_head']} | {run['n_embd']} | "
            f"{_fmt_int(run['params'])} | {_fmt(run['final_val_loss'], 4)} | "
            f"{_fmt(run['final_val_perplexity'], 2)} | "
            f"{_fmt(run['elapsed_s'], 1)} s |"
        )
    runs_table = (
        "\n".join(run_rows)
        if run_rows
        else "| _(no runs recorded)_ | — | — | — | — | — | — | — |"
    )

    fit_table = "\n".join(
        [
            f"| E | {_fmt(fit['E'], 4)} |",
            f"| A | {_fmt_coefficient(fit['A'])} |",
            f"| alpha | {_fmt(fit['alpha'], 3)} |",
            f"| R² | {_fmt(fit['r_squared'], 4)} |",
            f"| RMSE | {_fmt(fit['rmse'], 4)} |",
        ]
    )

    residual_rows = []
    for res in fit.get("residuals") or []:
        residual_rows.append(
            f"| {res['name']} | {_fmt_int(res['params'])} | "
            f"{_fmt(res['observed'], 4)} | {_fmt(res['predicted'], 4)} | "
            f"{_fmt_signed(res['residual'], 4)} |"
        )
    residuals_table = (
        "\n".join(residual_rows)
        if residual_rows
        else "| _(no residuals recorded)_ | — | — | — | — |"
    )

    rel = float(pred["rel_error_pct"])
    hit = bool(pred.get("within_5pct", rel <= 5.0))
    prediction_table = (
        f"| {pred['target']} | {_fmt_int(pred['params'])} | "
        f"{_fmt(pred['predicted_val_loss'], 4)} | "
        f"{_fmt(pred['observed_val_loss'], 4)} | "
        f"{_fmt(pred['abs_error'], 4)} | {rel:.2f}% | "
        f"{'yes' if hit else 'no'} |"
    )

    refit_line = (
        f"**Refit on all {len(runs)} sizes.** `{refit['formula']}`: "
        f"E = {_fmt(refit['E'], 4)}, A = {_fmt_coefficient(refit['A'])}, "
        f"alpha = {_fmt(refit['alpha'], 3)}, "
        f"R² = {_fmt(refit['r_squared'], 4)}, RMSE = {_fmt(refit['rmse'], 4)}."
    )

    if chart_link is not None:
        chart_block = f"![Scaling law]({chart_link})"
    else:
        chart_block = (
            "_Chart skipped: matplotlib is unavailable, so the scaling-law chart "
            "was not rendered._"
        )

    return f"""## Scaling law

{method}

**Runs.**

| Run | Layers | Heads | Dim | Params | Final val loss | Perplexity | Wall time |
|---|---:|---:|---:|---:|---:|---:|---:|
{runs_table}

**Fit parameters.**

| Parameter | Value |
|---|---:|
{fit_table}

**Residuals (fit sizes).**

| Run | Params | Observed | Predicted | Residual |
|---|---:|---:|---:|---:|
{residuals_table}

**Held-out prediction.**

| Target | Params | Predicted | Observed | Abs error | Rel error % | Within 5% target |
|---|---:|---:|---:|---:|---:|---|
{prediction_table}

{refit_line}

{chart_block}"""


def _lora_section(lora: dict, chart_link: str | None) -> str:
    cfg = lora["config"]
    task = lora["task"]
    model = lora["model"]
    baseline = lora["baseline"]
    lora_res = lora["lora"]
    samples = lora.get("samples") or []

    base_acc = _to_pct(baseline["accuracy"])
    lora_acc = _to_pct(lora_res["accuracy"])
    maj_acc = _to_pct(task["majority_baseline_accuracy"])
    acc_delta = lora_acc - base_acc
    base_loss = float(baseline["target_loss"])
    lora_loss = float(lora_res["target_loss"])
    loss_delta = lora_loss - base_loss
    base_ppl = float(baseline["target_perplexity"])
    lora_ppl = float(lora_res["target_perplexity"])
    ppl_delta = lora_ppl - base_ppl

    target_modules = ", ".join(f"`{name}`" for name in cfg["target_modules"])
    trainable_fraction = _to_pct(model["trainable_fraction"])

    task_text = (
        f"**Task.** Name extraction from TinyStories: each example gives a short "
        f"story context followed by `Question: What is the name of the character? "
        f"Answer:` and the target is the character's name. Examples are built "
        f"from the TinyStories train/val splits and balanced per name so each "
        f"name appears equally often. The question template is "
        f"`{task['question']}`."
    )

    dataset_table = "\n".join(
        [
            f"| Train examples | {_fmt_int(task['n_train'])} |",
            f"| Eval examples | {_fmt_int(task['n_eval'])} |",
            f"| Avg prompt tokens | {_fmt(task['avg_prompt_tokens'], 1)} |",
            f"| Avg target tokens | {_fmt(task['avg_target_tokens'], 1)} |",
            f"| Unique train names | {_fmt_int(task['unique_train_names'])} |",
            f"| Unique eval names | {_fmt_int(task['unique_eval_names'])} |",
            f"| Majority name | `{task['majority_name']}` |",
            f"| Majority baseline accuracy | {maj_acc:.1f}% |",
        ]
    )

    lora_table = "\n".join(
        [
            f"| Rank (r) | {_fmt_int(cfg['lora_r'])} |",
            f"| Alpha | {_fmt_param(cfg['lora_alpha'])} |",
            f"| Dropout | {_fmt_param(cfg['lora_dropout'])} |",
            f"| Target modules | {target_modules} |",
            f"| Trainable params | {_fmt_int(model['trainable_params'])} |",
            f"| Total params | {_fmt_int(model['total_params'])} |",
            f"| Trainable fraction | {trainable_fraction:.2f}% |",
        ]
    )

    train_table = "\n".join(
        [
            f"| Base checkpoint | `{_path_text(cfg['base_checkpoint'])}` |",
            f"| Learning rate | {_fmt_param(cfg['lr'])} |",
            f"| Weight decay | {_fmt_param(cfg['weight_decay'])} |",
            f"| Steps | {_fmt_int(cfg['steps'])} |",
            f"| Batch size | {_fmt_int(cfg['batch_size'])} |",
            f"| Eval interval | {_fmt_int(cfg['eval_interval'])} |",
            f"| Seed | {cfg['seed']} |",
        ]
    )

    results_table = "\n".join(
        [
            f"| Accuracy | {base_acc:.1f}% | {lora_acc:.1f}% | "
            f"{acc_delta:+.1f} pp |",
            f"| Target loss | {_fmt(base_loss, 4)} | {_fmt(lora_loss, 4)} | "
            f"{_fmt_signed(loss_delta, 4)} |",
            f"| Target perplexity | {_fmt(base_ppl, 2)} | {_fmt(lora_ppl, 2)} | "
            f"{_fmt_signed(ppl_delta, 2)} |",
        ]
    )

    sample_rows = []
    for sample in samples:
        prompt = _truncate_prompt(sample["prompt"])
        correct = (
            f"baseline: {'yes' if sample['baseline_correct'] else 'no'}, "
            f"LoRA: {'yes' if sample['lora_correct'] else 'no'}"
        )
        sample_rows.append(
            f"| {prompt} | {_md_cell(sample['gold'])} | "
            f"{_md_cell(sample['baseline_prediction'])} | "
            f"{_md_cell(sample['lora_prediction'])} | {correct} |"
        )
    samples_table = (
        "\n".join(sample_rows)
        if sample_rows
        else "| _(no samples recorded)_ | — | — | — | — |"
    )

    if chart_link is not None:
        chart_block = f"![LoRA training curve]({chart_link})"
    else:
        chart_block = (
            "_Chart skipped: matplotlib is unavailable, so the LoRA "
            "training-curve chart was not rendered._"
        )

    return f"""## LoRA fine-tuning

{task_text}

**Dataset.**

| Stat | Value |
|---|---:|
{dataset_table}

**LoRA configuration.**

| Setting | Value |
|---|---:|
{lora_table}

**Training configuration.**

| Setting | Value |
|---|---:|
{train_table}

**Results.**

| Metric | Prompt-only baseline | LoRA | Delta (LoRA − baseline) |
|---|---:|---:|---:|
{results_table}

LoRA best checkpoint: step {_fmt_int(lora_res['best_step'])}.

{chart_block}

**Sample predictions.**

| Prompt | Gold | Baseline prediction | LoRA prediction | Correct? |
|---|---|---|---|---|
{samples_table}"""


def _findings_section(scaling: dict, lora: dict) -> str:
    fit = scaling["fit"]
    pred = scaling["prediction"]
    refit = scaling["refit_all"]
    runs = scaling["runs"]
    fit_runs = [run for run in runs if run.get("fit")]

    r2 = float(fit["r_squared"])
    alpha = float(fit["alpha"])
    r2_phrase = "above" if r2 > 0.95 else "below"
    bullet_fit = (
        f"**Scaling fit:** R² = {r2:.4f} ({r2_phrase} the 0.95 target) with "
        f"alpha = {alpha:.3f}, E = {_fmt(fit['E'], 4)}, A = {_fmt_coefficient(fit['A'])}, "
        f"and RMSE = {_fmt(fit['rmse'], 4)} nats/token over {len(fit_runs)} fit "
        f"sizes. Refitting on all {len(runs)} sizes gives R² = "
        f"{_fmt(refit['r_squared'], 4)} and alpha = {_fmt(refit['alpha'], 3)}."
    )

    rel = float(pred["rel_error_pct"])
    hit = bool(pred.get("within_5pct", rel <= 5.0))
    pred_loss = float(pred["predicted_val_loss"])
    obs_loss = float(pred["observed_val_loss"])
    if pred_loss < obs_loss:
        direction = "underpredicted"
    elif pred_loss > obs_loss:
        direction = "overpredicted"
    else:
        direction = "matched"
    bullet_pred = (
        f"**Held-out prediction:** for `{pred['target']}` "
        f"({_fmt_int(pred['params'])} params), predicted {_fmt(pred_loss, 4)} vs "
        f"observed {_fmt(obs_loss, 4)} (abs error {_fmt(pred['abs_error'], 4)}, "
        f"relative error {rel:.2f}%) — {'within' if hit else 'outside'} the 5% "
        f"target; the fit {direction} the observed loss."
    )

    base_acc = _to_pct(lora["baseline"]["accuracy"])
    lora_acc = _to_pct(lora["lora"]["accuracy"])
    maj_acc = _to_pct(lora["task"]["majority_baseline_accuracy"])
    acc_gain = lora_acc - base_acc
    maj_gain = lora_acc - maj_acc
    if lora_acc > base_acc:
        beat_phrase = "beat the prompt-only baseline"
    elif lora_acc < base_acc:
        beat_phrase = "did not beat the prompt-only baseline"
    else:
        beat_phrase = "tied the prompt-only baseline"
    if lora_acc > maj_acc:
        maj_phrase = "above the majority baseline"
    elif lora_acc < maj_acc:
        maj_phrase = "below the majority baseline"
    else:
        maj_phrase = "equal to the majority baseline"
    bullet_acc = (
        f"**LoRA accuracy:** {lora_acc:.1f}% vs {base_acc:.1f}% for the "
        f"prompt-only baseline ({acc_gain:+.1f} pp) and {maj_acc:.1f}% for the "
        f"majority baseline ({maj_gain:+.1f} pp) at best step "
        f"{_fmt_int(lora['lora']['best_step'])} — {beat_phrase}; {maj_phrase}."
    )

    base_loss = float(lora["baseline"]["target_loss"])
    lora_loss = float(lora["lora"]["target_loss"])
    loss_delta = lora_loss - base_loss
    loss_pct = 100.0 * loss_delta / base_loss if base_loss else 0.0
    base_ppl = float(lora["baseline"]["target_perplexity"])
    lora_ppl = float(lora["lora"]["target_perplexity"])
    ppl_ratio = lora_ppl / base_ppl if base_ppl else 0.0
    ppl_pct = 100.0 * (lora_ppl - base_ppl) / base_ppl if base_ppl else 0.0
    if lora_loss < base_loss:
        loss_word = "improved"
    elif lora_loss > base_loss:
        loss_word = "worsened"
    else:
        loss_word = "was unchanged"
    bullet_loss = (
        f"**LoRA loss and perplexity:** target loss {_fmt(base_loss, 4)} → "
        f"{_fmt(lora_loss, 4)} ({_fmt_signed(loss_delta, 4)}, "
        f"{loss_pct:+.2f}%); target perplexity {_fmt(base_ppl, 2)} → "
        f"{_fmt(lora_ppl, 2)} (ratio {ppl_ratio:.3f}, {ppl_pct:+.2f}%) — "
        f"{loss_word}."
    )

    bullets = [bullet_fit, bullet_pred, bullet_acc, bullet_loss]
    return "## What the numbers say\n\n" + "\n".join(f"- {b}" for b in bullets)


def _caveats_section(scaling: dict, lora: dict) -> str:
    cfg = scaling["config"]
    lora_cfg = lora["config"]
    fit = scaling["fit"]
    pred = scaling["prediction"]
    task = lora["task"]
    model = lora["model"]
    runs = scaling["runs"]

    r2 = float(fit["r_squared"])
    rel = float(pred["rel_error_pct"])
    hit = bool(pred.get("within_5pct", rel <= 5.0))
    base_acc = _to_pct(lora["baseline"]["accuracy"])
    lora_acc = _to_pct(lora["lora"]["accuracy"])
    acc_gain = lora_acc - base_acc

    bullets = []
    if not hit:
        bullets.append(
            f"**Scaling prediction missed the 5% target:** predicted "
            f"{_fmt(pred['predicted_val_loss'], 4)} vs observed "
            f"{_fmt(pred['observed_val_loss'], 4)} for `{pred['target']}` "
            f"({_fmt_int(pred['params'])} params), relative error {rel:.2f}% "
            f"(abs error {_fmt(pred['abs_error'], 4)}) — above the 5% target."
        )
    if r2 <= 0.95:
        bullets.append(
            f"**Scaling fit below target:** R² = {r2:.4f} is below the 0.95 "
            f"target."
        )
    if lora_acc < base_acc:
        bullets.append(
            f"**LoRA did not beat the prompt-only baseline:** LoRA accuracy "
            f"{lora_acc:.1f}% vs {base_acc:.1f}% for the prompt-only baseline "
            f"({acc_gain:+.1f} pp); fine-tuning did not improve on prompting "
            f"alone."
        )
    elif lora_acc == base_acc:
        bullets.append(
            f"**LoRA tied the prompt-only baseline:** both reached "
            f"{lora_acc:.1f}% accuracy; fine-tuning produced no accuracy gain."
        )

    max_params = max(int(run["params"]) for run in runs)
    bullets.extend(
        [
            (
                f"**Single seed:** the scaling sweep used seed {cfg['seed']} and "
                f"the LoRA run used seed {lora_cfg['seed']}; there is no "
                f"multi-seed variance estimate or confidence interval, so the "
                f"prediction error and LoRA gain could be within seed noise."
            ),
            (
                f"**Tiny model:** the fine-tuned model has "
                f"{_fmt_int(model['total_params'])} parameters "
                f"({_fmt_int(model['total_params'] - model['trainable_params'])} "
                f"base + {_fmt_int(model['trainable_params'])} LoRA), and the "
                f"scaling sweep tops out at {_fmt_int(max_params)} parameters; "
                f"scaling behavior may differ at larger sizes."
            ),
            (
                f"**Small token budget:** each scaling run saw only "
                f"{_fmt_int(cfg['tokens_seen'])} tokens "
                f"({_fmt_int(cfg['max_steps'])} steps), so the losses are far "
                f"from convergence and the fitted law may not extrapolate."
            ),
            (
                "**Simple task:** name extraction is easy because the "
                "character's name appears in the story context, so high accuracy "
                "may reflect copying from the prompt rather than reasoning."
            ),
            (
                "**Weak prompt-only baseline:** the base model is not "
                "instruction-tuned, so the prompt-only baseline is weak; part of "
                "the LoRA gain may reflect format adaptation rather than task "
                "skill."
            ),
            (
                f"**Limited LoRA data:** LoRA was trained on "
                f"{_fmt_int(task['n_train'])} examples for "
                f"{_fmt_int(lora_cfg['steps'])} steps (batch size "
                f"{lora_cfg['batch_size']}), so the adapter may not generalize "
                f"beyond this small, balanced set."
            ),
            (
                f"**Single held-out size:** only one larger size "
                f"(`{pred['target']}`) was tested, so the 5% check is a single "
                f"point rather than a trend."
            ),
        ]
    )
    return "## What failed / caveats\n\n" + "\n".join(f"- {b}" for b in bullets)


def _next_steps_section(scaling: dict, lora: dict) -> str:
    cfg = scaling["config"]
    runs = scaling["runs"]
    max_params = max(int(run["params"]) for run in runs)
    bullets = [
        (
            "**Multi-seed runs:** repeat the scaling sweep and LoRA fine-tune "
            "with 3–5 seeds and report mean ± 95% CI so the prediction error and "
            "LoRA gain can be separated from seed noise."
        ),
        (
            f"**Larger models and more tokens:** extend the sweep beyond "
            f"{_fmt_int(max_params)} parameters and "
            f"{_fmt_int(cfg['tokens_seen'])} tokens (e.g. 2–4× the budget) to "
            f"test whether the fitted alpha and the 5% prediction hold out of "
            f"sample."
        ),
        (
            "**Harder downstream tasks:** evaluate LoRA on tasks where the "
            "answer is not copied from the context (e.g. arithmetic, ordering, "
            "or multi-hop questions) to see whether the gain persists."
        ),
        (
            "**Instruction-tuned baseline:** compare against an instruction-tuned "
            "or few-shot prompted baseline so the prompt-only comparison is not "
            "handicapped by the base model's format weakness."
        ),
        (
            "**Merge adapter and benchmark inference:** merge the LoRA adapter "
            "into the base weights, measure held-out accuracy/loss and inference "
            "latency/throughput, and check whether the adapter can be served "
            "without overhead."
        ),
    ]
    return "## Next steps\n\n" + "\n".join(f"- {b}" for b in bullets)


def _param_tick_label(value: float) -> str:
    if value >= 1e6:
        return f"{value / 1e6:g}M"
    if value >= 1e3:
        return f"{value / 1e3:g}k"
    return f"{value:g}"


def _relative_chart_link(chart_path: Path, out_path: Path) -> str:
    try:
        rel = os.path.relpath(chart_path.resolve(), out_path.parent.resolve())
    except ValueError:
        rel = chart_path.name
    return Path(rel).as_posix()


def _render_scaling_chart(scaling: dict, chart_path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import NullFormatter
    except ImportError:
        return False

    fit = scaling["fit"]
    pred = scaling["prediction"]
    runs = scaling["runs"]
    fit_runs = [run for run in runs if run.get("fit")]
    held_runs = [run for run in runs if not run.get("fit")]

    e = float(fit["E"])
    a = float(fit["A"])
    alpha = float(fit["alpha"])
    r2 = float(fit["r_squared"])

    all_params = [float(run["params"]) for run in runs]
    target_params = float(pred["params"])
    all_params.append(target_params)
    lo = min(all_params)
    hi = max(all_params)
    if hi > lo:
        log_lo, log_hi = math.log(lo), math.log(hi)
        n_grid = 200
        grid = [
            math.exp(log_lo + (log_hi - log_lo) * i / (n_grid - 1))
            for i in range(n_grid)
        ]
    else:
        grid = [lo]
    curve = [e + a * (n ** (-alpha)) for n in grid]

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax.plot(grid, curve, linewidth=2, color="tab:blue", label=r"fit: $E + A N^{-\alpha}$")
    ax.scatter(
        [float(run["params"]) for run in fit_runs],
        [float(run["final_val_loss"]) for run in fit_runs],
        marker="o",
        s=60,
        color="tab:blue",
        edgecolor="white",
        zorder=4,
        label="fit sizes",
    )
    if held_runs:
        ax.scatter(
            [float(run["params"]) for run in held_runs],
            [float(run["final_val_loss"]) for run in held_runs],
            marker="*",
            s=180,
            color="tab:red",
            edgecolor="black",
            zorder=5,
            label="held-out (observed)",
        )
    ax.scatter(
        [target_params],
        [float(pred["predicted_val_loss"])],
        marker="D",
        s=60,
        facecolors="none",
        edgecolors="tab:orange",
        linewidths=2,
        zorder=5,
        label="held-out (predicted)",
    )
    ax.annotate(
        f"{pred['target']}\n"
        f"predicted {float(pred['predicted_val_loss']):.4f}\n"
        f"observed {float(pred['observed_val_loss']):.4f}\n"
        f"rel error {float(pred['rel_error_pct']):.2f}%",
        xy=(target_params, float(pred["observed_val_loss"])),
        xytext=(12, 12),
        textcoords="offset points",
        fontsize=8,
        bbox=dict(
            boxstyle="round,pad=0.3",
            facecolor="white",
            edgecolor="gray",
            alpha=0.85,
        ),
    )
    ax.set_xscale("log")
    ax.set_xlim(lo * 0.85, hi * 1.15)
    tick_candidates = [1e4, 2e4, 5e4, 1e5, 2e5, 5e5, 1e6, 2e6, 5e6, 1e7, 2e7, 5e7]
    ticks = [tick for tick in tick_candidates if lo <= tick <= hi]
    if len(ticks) < 2:
        ticks = [lo, hi]
    ax.set_xticks(ticks)
    ax.set_xticklabels([_param_tick_label(tick) for tick in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Parameters (log scale)")
    ax.set_ylabel("Final validation loss (nats/token)")
    ax.set_title("Scaling law: final validation loss vs parameters")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    ax.text(
        0.03,
        0.05,
        f"$R^2$ = {r2:.4f}\n$\\alpha$ = {alpha:.3f}",
        transform=ax.transAxes,
        va="bottom",
        ha="left",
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


def _render_lora_chart(lora: dict, chart_path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    curve = sorted(lora.get("curve") or [], key=lambda point: int(point["step"]))
    baseline = lora["baseline"]
    task = lora["task"]
    baseline_acc = _to_pct(baseline["accuracy"])
    majority_acc = _to_pct(task["majority_baseline_accuracy"])
    baseline_loss = float(baseline["target_loss"])

    steps = [int(point["step"]) for point in curve]
    accs = [_to_pct(point["eval_accuracy"]) for point in curve]
    losses = [float(point["eval_loss"]) for point in curve]
    if not steps or steps[0] != 0:
        steps = [0] + steps
        accs = [baseline_acc] + accs
        losses = [baseline_loss] + losses

    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(11.0, 4.5))
    ax_acc.plot(
        steps,
        accs,
        marker="o",
        linewidth=2,
        color="tab:blue",
        label="LoRA eval accuracy",
    )
    ax_acc.scatter(
        [0],
        [baseline_acc],
        marker="s",
        s=70,
        color="tab:orange",
        zorder=5,
        label="prompt-only baseline (step 0)",
    )
    ax_acc.axhline(
        majority_acc,
        linestyle="--",
        color="gray",
        alpha=0.8,
        label=f"majority baseline ({majority_acc:.1f}%)",
    )
    ax_acc.set_xlabel("Training step")
    ax_acc.set_ylabel("Eval accuracy (%)")
    ax_acc.set_title("Eval accuracy vs step")
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend(fontsize=8)

    ax_loss.plot(
        steps,
        losses,
        marker="o",
        linewidth=2,
        color="tab:green",
        label="LoRA eval loss",
    )
    ax_loss.scatter(
        [0],
        [baseline_loss],
        marker="s",
        s=70,
        color="tab:orange",
        zorder=5,
        label="prompt-only baseline (step 0)",
    )
    ax_loss.set_xlabel("Training step")
    ax_loss.set_ylabel("Eval target loss (nats/token)")
    ax_loss.set_title("Eval loss vs step")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(fontsize=8)

    fig.suptitle("LoRA fine-tuning: name extraction")
    fig.tight_layout()
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    return True


def _build_report(
    scaling_results_path: str | Path = DEFAULT_SCALING_RESULTS,
    lora_results_path: str | Path = DEFAULT_LORA_RESULTS,
    out_path: str | Path = DEFAULT_OUT,
    scaling_chart_path: str | Path = DEFAULT_SCALING_CHART,
    lora_chart_path: str | Path = DEFAULT_LORA_CHART,
) -> tuple[str, bool, bool]:
    scaling = _load_json(scaling_results_path, SCALING_PRODUCER)
    lora = _load_json(lora_results_path, LORA_PRODUCER)

    out_path = Path(out_path)
    scaling_chart_path = Path(scaling_chart_path)
    lora_chart_path = Path(lora_chart_path)

    scaling_chart_written = _render_scaling_chart(scaling, scaling_chart_path)
    lora_chart_written = _render_lora_chart(lora, lora_chart_path)

    scaling_chart_link = (
        _relative_chart_link(scaling_chart_path, out_path)
        if scaling_chart_written
        else None
    )
    lora_chart_link = (
        _relative_chart_link(lora_chart_path, out_path)
        if lora_chart_written
        else None
    )

    sections = [
        "# Phase 3 — Training craft: scaling law and LoRA fine-tuning",
        _verdict(scaling, lora),
        _scaling_section(scaling, scaling_chart_link),
        _lora_section(lora, lora_chart_link),
        _findings_section(scaling, lora),
        _caveats_section(scaling, lora),
        _next_steps_section(scaling, lora),
    ]
    markdown = "\n\n".join(section.strip() for section in sections) + "\n"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")
    return markdown, scaling_chart_written, lora_chart_written


def build_report(
    scaling_results_path: str | Path = DEFAULT_SCALING_RESULTS,
    lora_results_path: str | Path = DEFAULT_LORA_RESULTS,
    out_path: str | Path = DEFAULT_OUT,
    scaling_chart_path: str | Path = DEFAULT_SCALING_CHART,
    lora_chart_path: str | Path = DEFAULT_LORA_CHART,
) -> str:
    """Render the Phase 3 report, write it to ``out_path``, and return the markdown."""
    markdown, _, _ = _build_report(
        scaling_results_path=scaling_results_path,
        lora_results_path=lora_results_path,
        out_path=out_path,
        scaling_chart_path=scaling_chart_path,
        lora_chart_path=lora_chart_path,
    )
    return markdown


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render the Phase 3 scaling-law and LoRA fine-tuning report."
    )
    parser.add_argument(
        "--scaling-results",
        default=DEFAULT_SCALING_RESULTS,
        help=f"phase 3 scaling results JSON (default: {DEFAULT_SCALING_RESULTS})",
    )
    parser.add_argument(
        "--lora-results",
        default=DEFAULT_LORA_RESULTS,
        help=f"phase 3 LoRA results JSON (default: {DEFAULT_LORA_RESULTS})",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT,
        help=f"markdown output path (default: {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--scaling-chart",
        default=DEFAULT_SCALING_CHART,
        help=f"scaling chart PNG output path (default: {DEFAULT_SCALING_CHART})",
    )
    parser.add_argument(
        "--lora-chart",
        default=DEFAULT_LORA_CHART,
        help=f"LoRA chart PNG output path (default: {DEFAULT_LORA_CHART})",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        _, scaling_chart_written, lora_chart_written = _build_report(
            scaling_results_path=args.scaling_results,
            lora_results_path=args.lora_results,
            out_path=args.out,
            scaling_chart_path=args.scaling_chart,
            lora_chart_path=args.lora_chart,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    print(f"Wrote report: {args.out}")
    if scaling_chart_written:
        print(f"Wrote scaling chart: {args.scaling_chart}")
    else:
        print(f"Skipped scaling chart (matplotlib unavailable): {args.scaling_chart}")
    if lora_chart_written:
        print(f"Wrote LoRA chart: {args.lora_chart}")
    else:
        print(f"Skipped LoRA chart (matplotlib unavailable): {args.lora_chart}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
