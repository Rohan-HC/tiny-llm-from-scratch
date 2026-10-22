"""Render the Phase 2 raw-vs-cleaned TinyStories report."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

DEFAULT_RESULTS = "reports/phase2_results.json"
DEFAULT_CLEANING_REPORT = "data/cleaned/cleaning_report.json"
DEFAULT_OUT = "reports/phase2.md"
DEFAULT_CHART = "reports/phase2_val_curve.png"

RESULTS_PRODUCER = "python -m tiny_llm.experiment"
CLEANING_PRODUCER = "python -m tiny_llm.clean"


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


def _fmt_signed_int(value: float | int) -> str:
    return f"{int(value):+,}"


def _fmt(value: float, digits: int) -> str:
    return f"{float(value):.{digits}f}"


def _fmt_signed(value: float, digits: int) -> str:
    return f"{float(value):+.{digits}f}"


def _pct(part: float, whole: float) -> float:
    return 100.0 * part / whole if whole else 0.0


def _fmt_param(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _comparison_metrics(results: dict) -> tuple[float, float, float]:
    raw = results["runs"]["raw"]
    clean = results["runs"]["clean"]
    raw_loss = float(raw["final_val_loss"])
    clean_loss = float(clean["final_val_loss"])
    raw_ppl = float(raw["final_val_perplexity"])
    clean_ppl = float(clean["final_val_perplexity"])
    delta = raw_loss - clean_loss
    delta_pct = _pct(delta, raw_loss)
    ppl_ratio = raw_ppl / clean_ppl if clean_ppl else 0.0
    comp = results.get("comparison", {})
    json_delta = comp.get("val_loss_delta")
    if isinstance(json_delta, (int, float)) and not isinstance(json_delta, bool):
        delta = float(json_delta)
    json_delta_pct = comp.get("val_loss_delta_pct")
    if isinstance(json_delta_pct, (int, float)) and not isinstance(
        json_delta_pct, bool
    ):
        delta_pct = float(json_delta_pct)
    json_ratio = comp.get("perplexity_ratio")
    if isinstance(json_ratio, (int, float)) and not isinstance(json_ratio, bool):
        ppl_ratio = float(json_ratio)
    return delta, delta_pct, ppl_ratio


def _ppl_change(raw_ppl: float, clean_ppl: float, ratio: float) -> str:
    if clean_ppl < raw_ppl:
        pct = _pct(raw_ppl - clean_ppl, raw_ppl)
        return (
            f"final perplexity fell from {raw_ppl:.2f} to {clean_ppl:.2f} "
            f"(raw/clean ratio {ratio:.3f}, {pct:.2f}% lower)"
        )
    if clean_ppl > raw_ppl:
        pct = _pct(clean_ppl - raw_ppl, raw_ppl)
        return (
            f"final perplexity rose from {raw_ppl:.2f} to {clean_ppl:.2f} "
            f"(raw/clean ratio {ratio:.3f}, {pct:.2f}% higher)"
        )
    return (
        f"final perplexity was unchanged at {raw_ppl:.2f} "
        f"(raw/clean ratio {ratio:.3f})"
    )


def _verdict(results: dict) -> str:
    raw = results["runs"]["raw"]
    clean = results["runs"]["clean"]
    raw_loss = float(raw["final_val_loss"])
    clean_loss = float(clean["final_val_loss"])
    raw_ppl = float(raw["final_val_perplexity"])
    clean_ppl = float(clean["final_val_perplexity"])
    delta, delta_pct, ppl_ratio = _comparison_metrics(results)
    ppl_phrase = _ppl_change(raw_ppl, clean_ppl, ppl_ratio)

    if clean_loss < raw_loss:
        return (
            f"**Verdict:** cleaned TinyStories had the lower held-out validation loss — "
            f"{clean_loss:.4f} vs {raw_loss:.4f} nats/token for raw "
            f"(raw − clean = {delta:+.4f} nats/token, {delta_pct:+.2f}%), "
            f"and {ppl_phrase}."
        )
    if raw_loss < clean_loss:
        return (
            f"**Verdict:** raw TinyStories had the lower held-out validation loss — "
            f"{raw_loss:.4f} vs {clean_loss:.4f} nats/token for cleaned "
            f"(raw − clean = {delta:+.4f} nats/token, {delta_pct:+.2f}%): "
            f"cleaning made held-out loss worse, and {ppl_phrase}."
        )
    return (
        f"**Verdict:** raw and cleaned tied on held-out validation loss at "
        f"{raw_loss:.4f} nats/token (raw − clean = {delta:+.4f}, {delta_pct:+.2f}%); "
        f"{ppl_phrase}."
    )


def _provenance_section() -> str:
    return """## Provenance and licensing

- **Corpus:** TinyStories (Ronen Eldan and Yuanzhi Li, 2023, arXiv:2305.07759).
- **File:** `TinyStoriesV2-GPT4-valid.txt` from the HuggingFace dataset `roneneldan/TinyStories`.
- **License:** CDLA-Sharing-1.0 (Community Data License Agreement – Sharing, Version 1.0).
- **Generation:** the corpus is synthetically generated (GPT-4), not human-authored.
- **Scope:** this experiment uses the valid split only; the raw file is split locally into train and validation, and cleaning is applied to the training split only."""


def _method_section(results: dict, cleaning: dict) -> str:
    cfg = results["config"]
    model = cfg["model"]
    train = cfg["train"]
    tok = results["tokenizer"]
    comp = results["comparison"]
    split = cleaning["split"]
    params = cleaning["params"]
    val = cleaning["val"]

    if cleaning["stages"]:
        stage_rows = "\n".join(
            f"| {stage['name']} | {_fmt_int(stage['input_docs'])} | "
            f"{_fmt_int(stage['dropped'])} | {_fmt_int(stage['remaining_docs'])} |"
            for stage in cleaning["stages"]
        )
    else:
        stage_rows = "| _(no stages recorded)_ | — | — | — |"

    if params:
        param_rows = "\n".join(
            f"| {name} | {_fmt_param(value)} |" for name, value in params.items()
        )
    else:
        param_rows = "| _(no parameters recorded)_ | — |"

    noise = cleaning.get("injected_noise")
    if isinstance(noise, dict) and noise.get("total"):
        noise_note = (
            f"\n\n**Noise-injection ablation.** This run is a controlled ablation: "
            f"{_fmt_int(noise['total'])} synthetic noise documents "
            f"({float(noise.get('rate', 0.0)) * 100:.1f}% of the raw training split — "
            "exact duplicates, near-duplicates, boilerplate, truncated stories, and "
            "repetitive text) were injected into the raw training split before "
            "cleaning. The validation split is the same untouched held-out split, so "
            "the comparison isolates how well cleaning recovers the injected noise."
        )
        split_sentence = (
            f"The raw corpus (`{str(cleaning['input']).replace(chr(92), '/')}`) was "
            f"split into train and validation with `val_fraction = "
            f"{_fmt_param(cleaning['val_fraction'])}` and `seed = {cleaning['seed']}`: "
            f"{_fmt_int(split['train_docs'])} training documents (raw + injected noise) "
            f"and {_fmt_int(split['val_docs'])} validation documents "
            f"({_fmt_int(split['total_docs'])} total)."
        )
    else:
        noise_note = ""
        split_sentence = (
            f"The raw corpus (`{str(cleaning['input']).replace(chr(92), '/')}`) was "
            f"split into train and validation with `val_fraction = "
            f"{_fmt_param(cleaning['val_fraction'])}` and `seed = {cleaning['seed']}`: "
            f"{_fmt_int(split['train_docs'])} training documents and "
            f"{_fmt_int(split['val_docs'])} validation documents "
            f"({_fmt_int(split['total_docs'])} total)."
        )

    return f"""## Method

**Split and cleaning scope.** {split_sentence} Cleaning was applied to the training split only; the validation split ({_fmt_int(val["docs"])} documents, {_fmt_int(val["chars"])} chars) was left untouched, so both runs are scored on the same raw held-out text.{noise_note}

**Cleaning stages (training split).**

| Stage | Input docs | Dropped | Remaining |
|---|---:|---:|---:|
{stage_rows}

**Cleaning parameters.**

| Parameter | Value |
|---|---:|
{param_rows}

**Tokenizer and training controls.** One byte-level BPE tokenizer (`vocab_size = {_fmt_int(tok["vocab_size"])}`) was trained on the raw training split and reused for both runs, so token counts and losses are directly comparable. Both runs used the same model config (`{cfg["config_path"]}`: {model["n_layer"]} layers, {model["n_head"]} heads, {model["n_embd"]} embedding dim, block size {model["block_size"]}, dropout {model["dropout"]}, tie_weights {model["tie_weights"]}), the same seed ({train["seed"]}), the same number of steps ({_fmt_int(train["max_steps"])}), and the same number of tokens seen ({_fmt_int(comp["tokens_seen"])}). Identical-compute checks: `same_seed = {comp["same_seed"]}`, `same_steps = {comp["same_steps"]}`, `same_val_set = {comp["same_val_set"]}`.

**Evaluation protocol.** Validation loss is the mean cross-entropy over {comp["eval_batches"]} batches × {train["batch_size"]} sequences × {model["block_size"]} tokens = {_fmt_int(comp["eval_tokens"])} tokens, evaluated every {train["eval_interval"]} steps. Final metrics are reported at step {_fmt_int(train["max_steps"])}."""


def _results_section(results: dict, chart_link: str | None) -> str:
    raw = results["runs"]["raw"]
    clean = results["runs"]["clean"]
    tok = results["tokenizer"]
    comp = results["comparison"]

    rows = [
        (
            "Train tokens",
            _fmt_int(raw["train_tokens"]),
            _fmt_int(clean["train_tokens"]),
            _fmt_signed_int(raw["train_tokens"] - clean["train_tokens"]),
        ),
        (
            "Chars/token",
            _fmt(tok["raw_chars_per_token"], 3),
            _fmt(tok["clean_chars_per_token"], 3),
            _fmt_signed(tok["raw_chars_per_token"] - tok["clean_chars_per_token"], 3),
        ),
        (
            "Bytes/token",
            _fmt(tok["raw_bytes_per_token"], 3),
            _fmt(tok["clean_bytes_per_token"], 3),
            _fmt_signed(tok["raw_bytes_per_token"] - tok["clean_bytes_per_token"], 3),
        ),
        (
            "Best val loss",
            _fmt(raw["best_val_loss"], 4),
            _fmt(clean["best_val_loss"], 4),
            _fmt_signed(raw["best_val_loss"] - clean["best_val_loss"], 4),
        ),
        (
            "Final val loss",
            _fmt(raw["final_val_loss"], 4),
            _fmt(clean["final_val_loss"], 4),
            _fmt_signed(raw["final_val_loss"] - clean["final_val_loss"], 4),
        ),
        (
            "Final perplexity",
            _fmt(raw["final_val_perplexity"], 2),
            _fmt(clean["final_val_perplexity"], 2),
            _fmt_signed(
                raw["final_val_perplexity"] - clean["final_val_perplexity"], 2
            ),
        ),
        (
            "Wall time",
            f"{_fmt(raw['elapsed_s'], 1)} s",
            f"{_fmt(clean['elapsed_s'], 1)} s",
            f"{_fmt_signed(raw['elapsed_s'] - clean['elapsed_s'], 1)} s",
        ),
    ]
    table = "\n".join(f"| {metric} | {r} | {c} | {d} |" for metric, r, c, d in rows)

    if chart_link is not None:
        chart_block = f"![Validation loss: raw vs cleaned]({chart_link})"
    else:
        chart_block = (
            "_Chart skipped: matplotlib is not installed, so the validation-loss "
            "curve was not rendered._"
        )

    raw_curve = {
        int(point["step"]): float(point["val_loss"])
        for point in raw["eval_curve"]
    }
    clean_curve = {
        int(point["step"]): float(point["val_loss"])
        for point in clean["eval_curve"]
    }
    steps = sorted(set(raw_curve) | set(clean_curve))
    if steps:
        curve_rows = "\n".join(
            f"| {step} | "
            f"{_fmt(raw_curve[step], 4) if step in raw_curve else '—'} | "
            f"{_fmt(clean_curve[step], 4) if step in clean_curve else '—'} |"
            for step in steps
        )
    else:
        curve_rows = "| — | — | — |"

    return f"""## Results

| Metric | Raw | Cleaned | Delta (raw − clean) |
|---|---:|---:|---:|
{table}

The Delta column is raw − clean, matching `delta_definition` in `phase2_results.json`: `{comp["delta_definition"]}`. For loss, perplexity, and wall time, a positive delta favors the cleaned run. Best val loss was reached at step {_fmt_int(raw["best_step"])} (raw) and step {_fmt_int(clean["best_step"])} (cleaned).

{chart_block}

**Validation loss by eval step.**

| Step | Raw val loss | Clean val loss |
|---:|---:|---:|
{curve_rows}"""


def _final_point(run: dict) -> dict | None:
    curve = run.get("eval_curve") or []
    if not curve:
        return None
    return max(curve, key=lambda point: int(point["step"]))


def _gap_word(gap: float) -> str:
    if gap <= 0.05:
        return "small"
    if gap <= 0.2:
        return "modest"
    return "notable"


def _findings_section(results: dict, cleaning: dict) -> str:
    tok = results["tokenizer"]
    raw = results["runs"]["raw"]
    clean = results["runs"]["clean"]
    train = cleaning["train"]
    stages = cleaning["stages"]

    raw_docs = int(train["raw_docs"])
    removed_docs = int(train["removed_docs"])
    removed_fraction = float(train["removed_fraction"])
    if stages:
        max_dropped = max(int(stage["dropped"]) for stage in stages)
        top_stages = [
            stage["name"] for stage in stages if int(stage["dropped"]) == max_dropped
        ]
        if max_dropped > 0:
            stage_phrase = (
                "The largest single stage was "
                + ", ".join(f"`{name}`" for name in top_stages)
                + f", which dropped {_fmt_int(max_dropped)} documents"
            )
            if raw_docs:
                stage_phrase += f" ({_pct(max_dropped, raw_docs):.2f}% of raw training docs)"
            stage_phrase += "."
        else:
            stage_phrase = "No stage dropped any documents."
    else:
        stage_phrase = "No cleaning stages were recorded."

    bullet_removed = (
        f"**Removed fraction:** cleaning removed {_fmt_int(removed_docs)} of "
        f"{_fmt_int(raw_docs)} training documents ({removed_fraction * 100:.2f}%), "
        f"leaving {_fmt_int(train['clean_docs'])} documents "
        f"({_fmt_int(train['clean_chars'])} chars vs {_fmt_int(train['raw_chars'])} raw). "
        f"{stage_phrase}"
    )

    raw_bpt = float(tok["raw_bytes_per_token"])
    clean_bpt = float(tok["clean_bytes_per_token"])
    bpt_delta = clean_bpt - raw_bpt
    bpt_pct = _pct(bpt_delta, raw_bpt)
    if clean_bpt > raw_bpt:
        compression_phrase = (
            f"Cleaned text compressed better under the shared tokenizer: "
            f"{clean_bpt:.3f} bytes/token vs {raw_bpt:.3f} for raw "
            f"({bpt_pct:+.2f}%), meaning fewer tokens per byte of text."
        )
    elif clean_bpt < raw_bpt:
        compression_phrase = (
            f"Cleaned text compressed worse under the shared tokenizer: "
            f"{clean_bpt:.3f} bytes/token vs {raw_bpt:.3f} for raw "
            f"({bpt_pct:+.2f}%), meaning more tokens per byte of text."
        )
    else:
        compression_phrase = (
            f"Both corpora compressed identically at {raw_bpt:.3f} bytes/token."
        )
    bullet_compression = f"**Compression:** {compression_phrase}"

    delta, delta_pct, _ = _comparison_metrics(results)
    if delta > 0:
        direction = "cleaned is lower (better)"
    elif delta < 0:
        direction = "cleaned is higher (worse)"
    else:
        direction = "no change"
    bullet_delta = (
        f"**Val-loss delta:** final val loss changed by {delta:+.4f} nats/token "
        f"({delta_pct:+.2f}%) under the raw − clean convention (positive favors "
        f"cleaned) — {direction}. This is a single-seed comparison, so there is no "
        f"estimate of run-to-run evaluation noise; treat the sign as suggestive "
        f"rather than statistically established."
    )

    raw_point = _final_point(raw)
    clean_point = _final_point(clean)
    if raw_point is not None and clean_point is not None:
        raw_gap = float(raw_point["val_loss"]) - float(raw_point["train_loss"])
        clean_gap = float(clean_point["val_loss"]) - float(clean_point["train_loss"])
        raw_step = int(raw_point["step"])
        clean_step = int(clean_point["step"])
        if raw_step == clean_step:
            step_phrase = f"step {raw_step:,}"
        else:
            step_phrase = f"step {raw_step:,} (raw) / {clean_step:,} (cleaned)"
        if max(raw_gap, clean_gap) <= 0.05:
            gap_verdict = (
                "Both gaps are small, so neither run shows meaningful overfitting "
                "at this budget."
            )
        elif clean_gap > raw_gap:
            gap_verdict = (
                f"The cleaned run has the larger gap "
                f"({_gap_word(clean_gap)} at this budget)."
            )
        elif raw_gap > clean_gap:
            gap_verdict = (
                f"The raw run has the larger gap "
                f"({_gap_word(raw_gap)} at this budget)."
            )
        else:
            gap_verdict = "Both runs show the same train–val gap."
        bullet_gap = (
            f"**Train–val gap (overfitting check):** at the final eval step "
            f"({step_phrase}), raw gap = {raw_gap:+.4f} nats/token "
            f"(train {float(raw_point['train_loss']):.4f}, "
            f"val {float(raw_point['val_loss']):.4f}) and cleaned gap = "
            f"{clean_gap:+.4f} (train {float(clean_point['train_loss']):.4f}, "
            f"val {float(clean_point['val_loss']):.4f}). {gap_verdict}"
        )
    else:
        bullet_gap = (
            "**Train–val gap (overfitting check):** eval curves are missing, so "
            "the final train–val gap could not be computed."
        )

    bullets = [bullet_removed, bullet_compression, bullet_delta, bullet_gap]
    return "## What the numbers say\n\n" + "\n".join(f"- {b}" for b in bullets)


def _caveats_section(results: dict, cleaning: dict) -> str:
    cfg = results["config"]
    model = cfg["model"]
    train_cfg = cfg["train"]
    comp = results["comparison"]
    stages = cleaning["stages"]
    near = cleaning["near_dedup"]
    train = cleaning["train"]

    zero_stages = [stage["name"] for stage in stages if int(stage["dropped"]) == 0]
    if len(zero_stages) == 1:
        zero_bullet = (
            f"**Stages with zero effect:** `{zero_stages[0]}` dropped 0 documents; "
            f"that filter had no effect on this corpus."
        )
    elif zero_stages:
        zero_bullet = (
            "**Stages with zero effect:** "
            + ", ".join(f"`{name}`" for name in zero_stages)
            + " dropped 0 documents; those filters had no effect on this corpus."
        )
    elif stages:
        zero_bullet = (
            "**Stages with zero effect:** none — every cleaning stage dropped at "
            "least one document."
        )
    else:
        zero_bullet = "**Stages with zero effect:** no cleaning stages were recorded."

    candidate_pairs = int(near["candidate_pairs"])
    duplicate_pairs = int(near["duplicate_pairs"])
    clusters = int(near["clusters"])
    docs_removed = int(near["docs_removed"])
    if candidate_pairs:
        near_bullet = (
            f"**Near-duplicate detection:** {_fmt_int(candidate_pairs)} candidate "
            f"pairs yielded {_fmt_int(duplicate_pairs)} duplicate pairs "
            f"({_pct(duplicate_pairs, candidate_pairs):.2f}%) in "
            f"{_fmt_int(clusters)} clusters, removing {_fmt_int(docs_removed)} documents."
        )
    else:
        near_bullet = (
            f"**Near-duplicate detection:** 0 candidate pairs were found, so "
            f"near-duplicate removal had nothing to act on "
            f"({_fmt_int(clusters)} clusters, {_fmt_int(docs_removed)} documents removed)."
        )

    bullets = [zero_bullet, near_bullet]

    if float(train["removed_fraction"]) == 0.0:
        bullets.append(
            "**No cleaning effect:** `removed_fraction` is 0.00%, so the cleaned "
            "run saw the same training documents as the raw run."
        )
    if not comp.get("same_seed", True):
        bullets.append(
            "**Seed mismatch:** the results JSON reports `same_seed = false`; the "
            "two runs did not use the same seed, so the comparison is confounded."
        )
    if not comp.get("same_steps", True):
        bullets.append(
            "**Step mismatch:** the results JSON reports `same_steps = false`; the "
            "two runs did not train for the same number of steps, so the comparison "
            "is not compute-matched."
        )
    if not comp.get("same_val_set", True):
        bullets.append(
            "**Validation-set mismatch:** the results JSON reports "
            "`same_val_set = false`; the two runs were not evaluated on the same "
            "validation set, so the delta is not a clean comparison."
        )

    bullets.extend(
        [
            (
                f"**Single seed:** both runs use seed {train_cfg['seed']}; there is "
                f"no multi-seed variance estimate or confidence interval, so the "
                f"delta could be within seed noise."
            ),
            (
                "**Single corpus:** only TinyStories (`TinyStoriesV2-GPT4-valid.txt`) "
                "is evaluated; the result may not transfer to other corpora or domains."
            ),
            (
                "**Raw validation set:** the validation split is drawn from the raw "
                "corpus and is not cleaned, so both runs are scored on raw held-out "
                "text; performance on a cleaned validation set is not measured."
            ),
            (
                f"**Small model and short budget:** {model['n_layer']} layers, "
                f"{model['n_head']} heads, {model['n_embd']}-dim, block size "
                f"{model['block_size']}, {_fmt_int(train_cfg['max_steps'])} steps and "
                f"{_fmt_int(comp['tokens_seen'])} tokens seen; the effect may differ "
                f"at larger scale or longer training."
            ),
        ]
    )

    return "## What failed / caveats\n\n" + "\n".join(f"- {b}" for b in bullets)


def _next_steps_section(results: dict) -> str:
    train_cfg = results["config"]["train"]
    comp = results["comparison"]
    bullets = [
        (
            f"**Multi-seed confidence intervals:** repeat both "
            f"{_fmt_int(train_cfg['max_steps'])}-step runs with at least 3–5 seeds "
            f"and report mean ± 95% CI (or a bootstrap CI) on final val loss to "
            f"separate the cleaning effect from seed noise."
        ),
        (
            "**Cleaned validation set:** build a held-out validation split cleaned "
            "with the same pipeline (or a separately curated clean set) and compare "
            "both models on clean and raw validation text."
        ),
        (
            f"**Larger model / longer training:** rerun the comparison with a larger "
            f"config (more layers or width) and a longer token budget than "
            f"{_fmt_int(comp['tokens_seen'])} tokens to see whether the delta grows "
            f"or shrinks with scale."
        ),
        (
            "**Per-corpus tokenizers:** train separate BPE tokenizers on the raw and "
            "cleaned training splits and compare compression (bytes/token) and "
            "downstream loss against the shared tokenizer used here."
        ),
        (
            "**Extend the corpus:** add the TinyStories training split or another "
            "licensed corpus to test whether the cleaning effect generalizes beyond "
            "this single valid split."
        ),
    ]
    return "## Next steps\n\n" + "\n".join(f"- {b}" for b in bullets)


def _relative_chart_link(chart_path: Path, out_path: Path) -> str:
    try:
        rel = os.path.relpath(chart_path.resolve(), out_path.parent.resolve())
    except ValueError:
        rel = chart_path.name
    return Path(rel).as_posix()


def _render_chart(results: dict, chart_path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    raw_curve = results["runs"]["raw"]["eval_curve"]
    clean_curve = results["runs"]["clean"]["eval_curve"]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(
        [int(point["step"]) for point in raw_curve],
        [float(point["val_loss"]) for point in raw_curve],
        marker="o",
        linewidth=2,
        label="raw",
    )
    ax.plot(
        [int(point["step"]) for point in clean_curve],
        [float(point["val_loss"]) for point in clean_curve],
        marker="s",
        linewidth=2,
        label="cleaned",
    )
    ax.set_xlabel("Training step")
    ax.set_ylabel("Validation loss (nats/token)")
    ax.set_title("Validation loss: raw vs cleaned TinyStories")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    return True


def _build_report(
    results_path: str | Path = DEFAULT_RESULTS,
    cleaning_report_path: str | Path = DEFAULT_CLEANING_REPORT,
    out_path: str | Path = DEFAULT_OUT,
    chart_path: str | Path = DEFAULT_CHART,
) -> tuple[str, bool]:
    results = _load_json(results_path, RESULTS_PRODUCER)
    cleaning = _load_json(cleaning_report_path, CLEANING_PRODUCER)

    out_path = Path(out_path)
    chart_path = Path(chart_path)

    chart_written = _render_chart(results, chart_path)
    chart_link = _relative_chart_link(chart_path, out_path) if chart_written else None

    sections = [
        "# Phase 2 — Data curation: raw vs cleaned TinyStories",
        _verdict(results),
        _provenance_section(),
        _method_section(results, cleaning),
        _results_section(results, chart_link),
        _findings_section(results, cleaning),
        _caveats_section(results, cleaning),
        _next_steps_section(results),
    ]
    markdown = "\n\n".join(section.strip() for section in sections) + "\n"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")
    return markdown, chart_written


def build_report(
    results_path: str | Path = DEFAULT_RESULTS,
    cleaning_report_path: str | Path = DEFAULT_CLEANING_REPORT,
    out_path: str | Path = DEFAULT_OUT,
    chart_path: str | Path = DEFAULT_CHART,
) -> str:
    """Render the Phase 2 report, write it to ``out_path``, and return the markdown."""
    markdown, _ = _build_report(
        results_path=results_path,
        cleaning_report_path=cleaning_report_path,
        out_path=out_path,
        chart_path=chart_path,
    )
    return markdown


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render the Phase 2 raw-vs-cleaned TinyStories report."
    )
    parser.add_argument(
        "--results",
        default=DEFAULT_RESULTS,
        help=f"phase 2 results JSON (default: {DEFAULT_RESULTS})",
    )
    parser.add_argument(
        "--cleaning-report",
        default=DEFAULT_CLEANING_REPORT,
        help=f"cleaning report JSON (default: {DEFAULT_CLEANING_REPORT})",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT,
        help=f"markdown output path (default: {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--chart",
        default=DEFAULT_CHART,
        help=f"chart PNG output path (default: {DEFAULT_CHART})",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        _, chart_written = _build_report(
            results_path=args.results,
            cleaning_report_path=args.cleaning_report,
            out_path=args.out,
            chart_path=args.chart,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    print(f"Wrote report: {args.out}")
    if chart_written:
        print(f"Wrote chart:  {args.chart}")
    else:
        print(f"Skipped chart (matplotlib unavailable): {args.chart}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
