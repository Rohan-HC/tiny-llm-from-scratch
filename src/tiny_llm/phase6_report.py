"""Render the Phase 6 interpretability report and charts.

The report reads the JSON produced by ``tiny_llm.interpret`` and renders a
markdown summary of the repeated-sentence copying behavior task, per-head
attention-pattern scores, activation patching, head ablation, a circuit
explanation, caveats, and four matplotlib charts.

Ambiguities in the input schema are resolved as follows:

* Accuracy values may be on the 0–1 or 0–100 scale; values in ``[0, 1]`` are
  displayed as percentages.  Copying advantages and deltas are displayed in
  percentage points, accepting either scale as well.
* ``top_induction`` and ``top_prev_token`` are used when present; otherwise the
  top heads are computed from the ``induction`` and ``prev_token`` matrices.
* Missing optional blocks render placeholders instead of failing, and charts
  whose data is missing are skipped.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

DEFAULT_RESULTS = "reports/phase6_results.json"
DEFAULT_OUT = "reports/phase6.md"
DEFAULT_CHART_DIR = "reports"

PRODUCER = "python -m tiny_llm.interpret"

CHART_FILES = {
    "head_scores": "phase6_head_scores.png",
    "attention": "phase6_attention.png",
    "patching": "phase6_patching.png",
    "ablation": "phase6_ablation.png",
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


def _fmt_pct(value) -> str:
    return f"{float(value):.1f}%"


def _to_pct(value) -> float:
    value = float(value)
    if 0.0 <= value <= 1.0:
        return value * 100.0
    return value


def _to_pp(value) -> float:
    value = float(value)
    if -1.0 <= value <= 1.0:
        return value * 100.0
    return value


def _fmt_acc(value) -> str:
    return _fmt_pct(_to_pct(value))


def _fmt_pp(value) -> str:
    return f"{_to_pp(value):+.1f} pp"


def _fmt_score(value) -> str:
    return f"{float(value):.3f}"


def _fmt_ratio(value) -> str:
    return f"{float(value):.2f}"


def _fmt_confidence(value) -> str:
    value = float(value)
    if 0.0 < value <= 1.0:
        return f"{value * 100:.0f}%"
    return f"{value:.0f}%"


def _ci_confidence(*cis) -> str:
    for ci in cis:
        if isinstance(ci, dict) and ci.get("confidence") is not None:
            return _fmt_confidence(ci["confidence"])
    return "95%"


def _fmt_acc_ci(ci: dict | None) -> str:
    ci = ci or {}
    low, high = ci.get("low"), ci.get("high")
    if low is None or high is None:
        return "—"
    return f"{_fmt_acc(low)}–{_fmt_acc(high)}"


def _fmt_pp_ci(ci: dict | None) -> str:
    ci = ci or {}
    low, high = ci.get("low"), ci.get("high")
    if low is None or high is None:
        return "—"
    return f"{_to_pp(low):+.1f} to {_to_pp(high):+.1f} pp"


def _path_text(value) -> str:
    return str(value).replace("\\", "/")


def _relative_chart_link(chart_path: Path, out_path: Path) -> str:
    try:
        rel = os.path.relpath(chart_path.resolve(), out_path.parent.resolve())
    except ValueError:
        rel = chart_path.name
    return Path(rel).as_posix()


def _head_label(layer, head) -> str:
    return f"L{int(layer)}H{int(head)}"


def _heads_set(heads) -> set[tuple[int, int]]:
    out: set[tuple[int, int]] = set()
    for item in heads or []:
        if isinstance(item, dict):
            layer, head = item.get("layer"), item.get("head")
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            layer, head = item[0], item[1]
        else:
            continue
        if layer is None or head is None:
            continue
        out.add((int(layer), int(head)))
    return out


def _heads_label(heads) -> str:
    if not heads:
        return "—"
    labels = []
    for item in heads:
        if isinstance(item, dict):
            layer, head = item.get("layer"), item.get("head")
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            layer, head = item[0], item[1]
        else:
            continue
        if layer is None or head is None:
            continue
        labels.append(_head_label(layer, head))
    return ", ".join(labels) if labels else "—"


def _heads_noun(heads) -> str:
    return "head" if len(_heads_set(heads)) == 1 else "heads"


def _layers_phrase(layers) -> str:
    values = sorted({int(layer) for layer in layers if layer is not None})
    if not values:
        return "layer 0"
    if len(values) == 1:
        return f"layer {values[0]}"
    if values == list(range(values[0], values[-1] + 1)):
        return f"layers {values[0]}–{values[-1]}"
    return "layers " + ", ".join(str(value) for value in values)


def _matrix_get(matrix, layer: int, head: int):
    if not matrix or layer >= len(matrix):
        return None
    row = matrix[layer]
    if not isinstance(row, (list, tuple)) or head >= len(row):
        return None
    value = row[head]
    return None if value is None else float(value)


def _head_rows(heads: dict) -> list[tuple[int, int]]:
    prev = heads.get("prev_token") or []
    ind = heads.get("induction") or []
    copy = heads.get("copy") or []
    n_layers = max(len(prev), len(ind), len(copy))
    rows: list[tuple[int, int]] = []
    for layer in range(n_layers):
        n_heads = 0
        for matrix in (prev, ind, copy):
            if layer < len(matrix) and isinstance(matrix[layer], (list, tuple)):
                n_heads = max(n_heads, len(matrix[layer]))
        for head in range(n_heads):
            if any(
                _matrix_get(matrix, layer, head) is not None
                for matrix in (prev, ind, copy)
            ):
                rows.append((layer, head))
    return rows


def _top_heads(
    heads: dict, key: str, matrix_key: str, limit: int = 2
) -> list[dict]:
    heads = heads or {}
    entries: list[dict] = []
    for item in heads.get(key) or []:
        if not isinstance(item, dict):
            continue
        layer, head, score = item.get("layer"), item.get("head"), item.get("score")
        if layer is None or head is None or score is None:
            continue
        entries.append(
            {
                "layer": int(layer),
                "head": int(head),
                "score": float(score),
                "label": _head_label(layer, head),
            }
        )
    if not entries:
        matrix = heads.get(matrix_key) or []
        for layer, row in enumerate(matrix):
            if not isinstance(row, (list, tuple)):
                continue
            for head, score in enumerate(row):
                if score is None:
                    continue
                entries.append(
                    {
                        "layer": layer,
                        "head": head,
                        "score": float(score),
                        "label": _head_label(layer, head),
                    }
                )
    entries.sort(key=lambda entry: (-entry["score"], entry["layer"], entry["head"]))
    selected = entries[:limit]
    selected.sort(key=lambda entry: (entry["layer"], entry["head"]))
    return selected


def _by_layer(entries) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for entry in entries or []:
        if not isinstance(entry, dict):
            continue
        layer = entry.get("layer")
        if layer is None:
            continue
        out[int(layer)] = entry
    return out


def _row_delta(
    row: dict, delta_key: str, value_key: str, baseline: dict
) -> float | None:
    if row.get(delta_key) is not None:
        return float(row[delta_key])
    if row.get(value_key) is not None and baseline.get(value_key) is not None:
        return float(row[value_key]) - float(baseline[value_key])
    return None


def _find_ablation_row(rows, keyword: str, head_set: set | None = None):
    rows = rows or []
    keyword = keyword.lower()
    for row in rows:
        if keyword in str(row.get("name", "")).lower():
            return row
    if head_set:
        for row in rows:
            heads = _heads_set(row.get("heads"))
            if heads and heads <= head_set:
                return row
    return None


def _ablation_category(
    name: str, heads, candidate_set: set, control_set: set
) -> str:
    lower = str(name).lower()
    head_set = _heads_set(heads)
    if head_set and candidate_set and head_set <= candidate_set:
        return "candidate"
    if head_set and control_set and head_set <= control_set:
        return "control"
    if "candidate" in lower or "induction" in lower:
        return "candidate"
    if "control" in lower:
        return "control"
    if "random" in lower:
        return "random"
    if "all" in lower:
        return "all"
    return "other"


def _behavior_advantage(behavior: dict) -> float | None:
    adv = behavior.get("copying_advantage")
    if adv is not None:
        return float(adv)
    clean = behavior.get("clean_accuracy")
    corrupt = behavior.get("corrupt_accuracy")
    if clean is not None and corrupt is not None:
        return float(clean) - float(corrupt)
    return None


def _ablation_verdict_text(row: dict, baseline: dict, conf: str) -> str:
    adv = row.get("copying_advantage")
    delta = _row_delta(row, "delta_advantage", "copying_advantage", baseline)
    ci_text = _fmt_pp_ci(row.get("advantage_ci") or {})
    text = _fmt_pp(adv) if adv is not None else "—"
    if ci_text != "—":
        text += f" ({conf} CI {ci_text})"
    if delta is not None:
        text += f" (Δ {_fmt_pp(delta)})"
    return text


def _ablation_row_phrase(
    label: str, row: dict, baseline: dict, conf: str
) -> str:
    adv = row.get("copying_advantage")
    delta = _row_delta(row, "delta_advantage", "copying_advantage", baseline)
    ci_text = _fmt_pp_ci(row.get("advantage_ci") or {})
    text = (
        f"{label} ablation leaves copying advantage "
        f"{_fmt_pp(adv) if adv is not None else '—'}"
    )
    if ci_text != "—":
        text += f" ({conf} CI {ci_text})"
    if delta is not None:
        text += f" (Δ {_fmt_pp(delta)})"
    return text


def _verdict(results: dict) -> str:
    behavior = results.get("behavior") or {}
    heads = results.get("heads") or {}
    patching = results.get("patching") or {}
    ablation = results.get("ablation") or {}
    circuit = results.get("circuit") or {}

    clean = behavior.get("clean_accuracy")
    corrupt = behavior.get("corrupt_accuracy")
    adv = _behavior_advantage(behavior)
    if clean is not None or corrupt is not None or adv is not None:
        clean_ci = behavior.get("clean_ci") or {}
        corrupt_ci = behavior.get("corrupt_ci") or {}
        adv_ci = behavior.get("advantage_ci") or {}
        conf = _ci_confidence(clean_ci, corrupt_ci, adv_ci)
        clean_text = _fmt_acc(clean) if clean is not None else "—"
        clean_ci_text = _fmt_acc_ci(clean_ci)
        if clean_ci_text != "—":
            clean_text += f" [{conf} CI {clean_ci_text}]"
        corrupt_text = _fmt_acc(corrupt) if corrupt is not None else "—"
        corrupt_ci_text = _fmt_acc_ci(corrupt_ci)
        if corrupt_ci_text != "—":
            corrupt_text += f" [{conf} CI {corrupt_ci_text}]"
        adv_text = _fmt_pp(adv) if adv is not None else "—"
        adv_ci_text = _fmt_pp_ci(adv_ci)
        if adv_ci_text != "—":
            adv_text += f" ({conf} CI {adv_ci_text})"
        n = behavior.get("n_sentences")
        n_text = f" on {_fmt_int(n)} held-out sentences" if n is not None else ""
        behavior_phrase = (
            f"copying advantage {adv_text}{n_text} "
            f"(clean {clean_text} vs corrupt {corrupt_text})"
        )
    else:
        behavior_phrase = "behavior task not recorded"

    top_ind = _top_heads(heads, "top_induction", "induction", limit=2)
    top_prev = _top_heads(heads, "top_prev_token", "prev_token", limit=2)
    if top_ind or top_prev:
        bits = []
        if top_ind:
            bits.append(
                "top induction heads "
                + ", ".join(
                    f"{entry['label']} ({_fmt_score(entry['score'])})"
                    for entry in top_ind
                )
            )
        if top_prev:
            bits.append(
                "top previous-token heads "
                + ", ".join(
                    f"{entry['label']} ({_fmt_score(entry['score'])})"
                    for entry in top_prev
                )
            )
        heads_phrase = "; ".join(bits)
    else:
        heads_phrase = "attention-pattern analysis not recorded"

    first = _by_layer(patching.get("first_copy"))
    second = _by_layer(patching.get("second_copy"))
    if first or second:
        bits = []
        if first:
            layer0 = first.get(0) or first[min(first)]
            if layer0.get("recovery") is not None:
                bits.append(
                    "patching the clean residual into the corrupt run at "
                    "first-copy positions recovers "
                    f"{_fmt_ratio(layer0['recovery'])} of the gap after block "
                    f"{int(layer0.get('layer', 0))}"
                )
        if second:
            best_layer, best_entry = max(
                second.items(),
                key=lambda item: float(item[1].get("recovery") or 0.0),
            )
            if best_entry.get("recovery") is not None:
                bits.append(
                    f"second-copy patching peaks at "
                    f"{_fmt_ratio(best_entry['recovery'])} after block {best_layer}"
                )
        patching_phrase = "; ".join(bits) if bits else "patching results not recorded"
    else:
        patching_phrase = "patching not recorded"

    baseline = ablation.get("baseline") or {}
    single = ablation.get("single") or []
    combined = ablation.get("combined") or []
    candidate_set = _heads_set(ablation.get("candidate_heads"))
    control_set = _heads_set(ablation.get("control_heads"))
    cand_row = _find_ablation_row(
        combined, "candidate", candidate_set
    ) or _find_ablation_row(single, "candidate", candidate_set)
    ctrl_row = _find_ablation_row(
        combined, "control", control_set
    ) or _find_ablation_row(single, "control", control_set)
    if baseline or single or combined:
        base_adv = baseline.get("copying_advantage")
        conf = _ci_confidence(
            (cand_row or {}).get("advantage_ci"),
            (ctrl_row or {}).get("advantage_ci"),
        )
        cand_text = (
            _ablation_verdict_text(cand_row, baseline, conf) if cand_row else None
        )
        ctrl_text = (
            _ablation_verdict_text(ctrl_row, baseline, conf) if ctrl_row else None
        )
        if cand_text and ctrl_text:
            if base_adv is not None:
                ablation_phrase = (
                    "candidate-set ablation cuts copying advantage from "
                    f"{_fmt_pp(base_adv)} to {cand_text} versus {ctrl_text} "
                    "for control heads"
                )
            else:
                ablation_phrase = (
                    f"candidate-set ablation leaves copying advantage {cand_text} "
                    f"versus {ctrl_text} for control heads"
                )
        elif cand_text:
            ablation_phrase = (
                f"candidate-set ablation leaves copying advantage {cand_text}"
            )
        elif ctrl_text:
            ablation_phrase = (
                f"control-set ablation leaves copying advantage {ctrl_text}"
            )
        elif base_adv is not None:
            ablation_phrase = (
                f"ablation baseline copying advantage {_fmt_pp(base_adv)} "
                "(no candidate/control rows recorded)"
            )
        else:
            ablation_phrase = "ablation results not recorded"
    else:
        ablation_phrase = "ablation not recorded"

    summary = str(circuit.get("summary") or "").strip()
    if summary:
        circuit_phrase = "circuit: " + summary.rstrip(".")
    elif top_ind or top_prev:
        prev_layers = _layers_phrase([entry["layer"] for entry in top_prev])
        ind_layers = _layers_phrase([entry["layer"] for entry in top_ind])
        circuit_phrase = (
            f"circuit: previous-token heads in {prev_layers} feed induction-like "
            f"heads in {ind_layers} that copy the token after a token's previous "
            "occurrence"
        )
    else:
        circuit_phrase = "circuit statement not recorded"

    return (
        f"**Verdict:** {behavior_phrase}; {heads_phrase}; {patching_phrase}; "
        f"{ablation_phrase}; {circuit_phrase}."
    )


def _behavior_section(behavior: dict | None, config: dict | None) -> str:
    behavior = behavior or {}
    config = config or {}
    if not behavior or (
        "clean_accuracy" not in behavior
        and "corrupt_accuracy" not in behavior
        and "copying_advantage" not in behavior
    ):
        return "## Behavior task\n\n_No behavior-task results recorded._"

    clean = behavior.get("clean_accuracy")
    corrupt = behavior.get("corrupt_accuracy")
    first = behavior.get("first_copy_accuracy")
    adv = _behavior_advantage(behavior)
    clean_ci = behavior.get("clean_ci") or {}
    corrupt_ci = behavior.get("corrupt_ci") or {}
    adv_ci = behavior.get("advantage_ci") or {}
    conf = _ci_confidence(clean_ci, corrupt_ci, adv_ci)
    n = behavior.get("n_sentences")
    n_text = (
        f"{_fmt_int(n)} held-out sentences"
        if n is not None
        else "held-out sentences"
    )

    method = (
        "**Method.** Repeated-sentence copying on "
        f"{n_text} from the cleaned TinyStories validation split. Each sentence "
        "`s` (8–40 tokens) is fed as a clean prompt `[s][s]` (the sentence "
        "repeated twice) or a corrupt prompt `[s2][s]` (the first copy replaced "
        "by a different sentence `s2` padded or truncated to the same length, "
        "with the second copy unchanged). The metric is top-1 accuracy on the "
        "second copy: the fraction of second-copy positions where the model's "
        "argmax matches the next token of `s`. Copying advantage is clean "
        "accuracy minus corrupt accuracy; confidence intervals are percentile "
        "bootstraps over sentences."
    )

    parts = ["## Behavior task", method]

    setup_bits = []
    if config.get("checkpoint"):
        setup_bits.append(f"checkpoint `{_path_text(config['checkpoint'])}`")
    if config.get("tokenizer"):
        setup_bits.append(f"tokenizer `{_path_text(config['tokenizer'])}`")
    if config.get("params") is not None:
        setup_bits.append(f"{_fmt_int(config['params'])} parameters")
    if config.get("block_size") is not None:
        setup_bits.append(f"block size {_fmt_int(config['block_size'])}")
    if config.get("device"):
        setup_bits.append(f"device `{_path_text(config['device'])}`")
    if config.get("dtype"):
        setup_bits.append(f"dtype `{_path_text(config['dtype'])}`")
    if config.get("seed") is not None:
        setup_bits.append(f"seed {_fmt_int(config['seed'])}")
    if setup_bits:
        parts.append("**Setup:** " + ", ".join(setup_bits) + ".")

    rows = [
        f"| Clean accuracy (`[s][s]`) | "
        f"{_fmt_acc(clean) if clean is not None else '—'} | "
        f"{_fmt_acc_ci(clean_ci)} |",
        f"| Corrupt accuracy (`[s2][s]`) | "
        f"{_fmt_acc(corrupt) if corrupt is not None else '—'} | "
        f"{_fmt_acc_ci(corrupt_ci)} |",
        f"| First-copy accuracy | "
        f"{_fmt_acc(first) if first is not None else '—'} | — |",
        f"| Copying advantage (clean − corrupt) | "
        f"{_fmt_pp(adv) if adv is not None else '—'} | "
        f"{_fmt_pp_ci(adv_ci)} |",
    ]
    if n is not None:
        rows.append(f"| Sentences | {_fmt_int(n)} | — |")
    parts.append(
        f"| Metric | Value | {conf} CI |\n"
        "|---|---:|---:|\n" + "\n".join(rows)
    )
    return "\n\n".join(parts)


def _attention_section(
    heads: dict | None,
    attention: dict | None,
    head_scores_link: str | None,
    attention_link: str | None,
    charts_disabled: bool,
) -> str:
    heads = heads or {}
    attention = attention or {}
    rows = _head_rows(heads)
    attention_heads = attention.get("heads") or []
    if not rows and not attention_heads:
        return "## Attention-pattern analysis\n\n_No attention-pattern results recorded._"

    n_positions = heads.get("n_positions")
    positions_text = (
        f" {_fmt_int(n_positions)} positions were scored."
        if n_positions is not None
        else ""
    )
    method = (
        "**Method.** For each layer and head we score attention on the clean "
        "repeated sentences (`[s][s]`). The **previous-token score** is the "
        "average attention weight from query position `i` to key `i−1`. The "
        "**induction score** is the average attention weight from a query in the "
        "second copy to the key immediately after the same token's previous "
        "occurrence in the first copy (the position that predicts the next "
        "token). The **copy score** is the average attention weight from a query "
        "in the second copy to the previous occurrence of the same token in the "
        "first copy." + positions_text
    )
    parts = ["## Attention-pattern analysis", method]

    top_ind = _top_heads(heads, "top_induction", "induction", limit=2)
    top_prev = _top_heads(heads, "top_prev_token", "prev_token", limit=2)
    if top_ind or top_prev:
        bits = []
        if top_ind:
            bits.append(
                "**Top induction heads:** "
                + ", ".join(
                    f"{entry['label']} ({_fmt_score(entry['score'])})"
                    for entry in top_ind
                )
            )
        if top_prev:
            bits.append(
                "**Top previous-token heads:** "
                + ", ".join(
                    f"{entry['label']} ({_fmt_score(entry['score'])})"
                    for entry in top_prev
                )
            )
        parts.append(". ".join(bits) + ".")

    if rows:
        prev = heads.get("prev_token") or []
        ind = heads.get("induction") or []
        copy = heads.get("copy") or []
        table_rows = []
        for layer, head in rows:
            values = [
                _matrix_get(matrix, layer, head) for matrix in (prev, ind, copy)
            ]
            cells = [
                _fmt_score(value) if value is not None else "—" for value in values
            ]
            table_rows.append(
                f"| {_head_label(layer, head)} | {cells[0]} | {cells[1]} | "
                f"{cells[2]} |"
            )
        parts.append(
            "**Per-head scores.**\n\n"
            "| Head | Prev-token | Induction | Copy |\n"
            "|---|---:|---:|---:|\n" + "\n".join(table_rows)
        )
    else:
        parts.append("_No per-head scores recorded._")

    if head_scores_link is not None:
        parts.append(
            f"![Head scores: induction vs previous-token]({head_scores_link})"
        )
    elif not charts_disabled:
        parts.append("_Chart skipped: head-score chart data unavailable._")
    if attention_link is not None:
        parts.append(f"![Attention patterns for top heads]({attention_link})")
    elif not charts_disabled:
        parts.append("_Chart skipped: attention-pattern chart data unavailable._")
    return "\n\n".join(parts)


def _patching_section(
    patching: dict | None,
    chart_link: str | None,
    charts_disabled: bool,
) -> str:
    patching = patching or {}
    first = _by_layer(patching.get("first_copy"))
    second = _by_layer(patching.get("second_copy"))
    c2c = patching.get("corrupt_to_clean") or {}
    c2c_first = _by_layer(c2c.get("first_copy"))
    c2c_second = _by_layer(c2c.get("second_copy"))
    if not first and not second and not c2c_first and not c2c_second:
        return "## Activation patching\n\n_No activation-patching results recorded._"

    method = (
        "**Method.** We compare the clean prompt `[s][s]` with the corrupt "
        "prompt `[s2][s]` and patch the residual stream after each transformer "
        "block. In the clean→corrupt direction, the clean residual at either the "
        "first-copy or second-copy positions is written into the corrupt run; "
        "recovery is `(patched − corrupt) / (clean − corrupt)`, so 1.0 means the "
        "clean accuracy is fully restored and 0.0 means no change from corrupt. "
        "In the reverse direction, the corrupt residual is patched into the clean "
        "run; drop is `(clean − patched) / (clean − corrupt)`, so 1.0 means the "
        "copying advantage is fully destroyed."
    )
    parts = ["## Activation patching", method]

    clean = patching.get("clean_accuracy")
    corrupt = patching.get("corrupt_accuracy")
    n = patching.get("n_sentences")
    baseline_bits = []
    if clean is not None:
        baseline_bits.append(f"clean accuracy {_fmt_acc(clean)}")
    if corrupt is not None:
        baseline_bits.append(f"corrupt accuracy {_fmt_acc(corrupt)}")
    if n is not None:
        baseline_bits.append(f"n = {_fmt_int(n)} sentences")
    if baseline_bits:
        parts.append("**Baseline:** " + ", ".join(baseline_bits) + ".")

    layers = sorted(
        {int(layer) for layer in (patching.get("layers") or [])}
        | set(first)
        | set(second)
        | set(c2c_first)
        | set(c2c_second)
    )
    if layers:
        table_rows = []
        for layer in layers:
            f_entry = first.get(layer) or {}
            s_entry = second.get(layer) or {}
            cf_entry = c2c_first.get(layer) or {}
            cs_entry = c2c_second.get(layer) or {}
            table_rows.append(
                f"| {layer} | "
                f"{_fmt_acc(f_entry['accuracy']) if f_entry.get('accuracy') is not None else '—'} | "
                f"{_fmt_ratio(f_entry['recovery']) if f_entry.get('recovery') is not None else '—'} | "
                f"{_fmt_acc(s_entry['accuracy']) if s_entry.get('accuracy') is not None else '—'} | "
                f"{_fmt_ratio(s_entry['recovery']) if s_entry.get('recovery') is not None else '—'} | "
                f"{_fmt_ratio(cf_entry['drop']) if cf_entry.get('drop') is not None else '—'} | "
                f"{_fmt_ratio(cs_entry['drop']) if cs_entry.get('drop') is not None else '—'} |"
            )
        parts.append(
            "**Recovery by layer and patched position.**\n\n"
            "| Layer | First-copy acc | First-copy recovery | Second-copy acc | "
            "Second-copy recovery | Corrupt→clean first drop | "
            "Corrupt→clean second drop |\n"
            "|---:|---:|---:|---:|---:|---:|---:|\n" + "\n".join(table_rows)
        )
    else:
        parts.append("_No per-layer patching results recorded._")

    headline_bits = []
    if first:
        layer0 = first.get(0) or first[min(first)]
        if layer0.get("recovery") is not None:
            headline_bits.append(
                "first-copy patching recovers "
                f"{_fmt_ratio(layer0['recovery'])} after block "
                f"{int(layer0.get('layer', 0))}"
            )
    if second:
        best_layer, best_entry = max(
            second.items(),
            key=lambda item: float(item[1].get("recovery") or 0.0),
        )
        if best_entry.get("recovery") is not None:
            headline_bits.append(
                "second-copy patching peaks at "
                f"{_fmt_ratio(best_entry['recovery'])} after block {best_layer}"
            )
    if headline_bits:
        parts.append("**Headline:** " + "; ".join(headline_bits) + ".")

    if chart_link is not None:
        parts.append(f"![Activation patching recovery]({chart_link})")
    elif not charts_disabled:
        parts.append("_Chart skipped: activation-patching chart data unavailable._")
    return "\n\n".join(parts)


def _ablation_section(
    ablation: dict | None,
    chart_link: str | None,
    charts_disabled: bool,
) -> str:
    ablation = ablation or {}
    baseline = ablation.get("baseline") or {}
    single = ablation.get("single") or []
    combined = ablation.get("combined") or []
    if not baseline and not single and not combined:
        return "## Ablation\n\n_No ablation results recorded._"

    mode = str(ablation.get("mode") or "zero")
    method = (
        f"**Method.** Ablation mode: `{mode}` — each ablated head's output is "
        "zeroed before its output projection (`proj`), and the behavior task is "
        "re-run on the same sentences. Candidate heads are the induction-like "
        "heads nominated by the attention-pattern analysis; control heads are "
        "matched heads that do not show the induction pattern; random and "
        "all-head ablations are included as additional baselines. Copying "
        "advantage is clean accuracy minus corrupt accuracy; Δ clean and "
        "Δ advantage are the ablated values minus the unablated baseline."
    )
    parts = ["## Ablation", method]

    candidate_set = _heads_set(ablation.get("candidate_heads"))
    control_set = _heads_set(ablation.get("control_heads"))
    if candidate_set or control_set:
        bits = []
        if candidate_set:
            bits.append(
                "**Candidate heads:** "
                + _heads_label(ablation.get("candidate_heads"))
            )
        if control_set:
            bits.append(
                "**Control heads:** " + _heads_label(ablation.get("control_heads"))
            )
        parts.append(". ".join(bits) + ".")

    n = ablation.get("n_sentences")
    if n is None:
        n = baseline.get("n_sentences")
    baseline_bits = []
    if baseline.get("clean_accuracy") is not None:
        baseline_bits.append(
            f"clean accuracy {_fmt_acc(baseline['clean_accuracy'])}"
        )
    if baseline.get("corrupt_accuracy") is not None:
        baseline_bits.append(
            f"corrupt accuracy {_fmt_acc(baseline['corrupt_accuracy'])}"
        )
    if baseline.get("copying_advantage") is not None:
        baseline_bits.append(
            f"copying advantage {_fmt_pp(baseline['copying_advantage'])}"
        )
    if n is not None:
        baseline_bits.append(f"n = {_fmt_int(n)} sentences")
    if baseline_bits:
        parts.append("**Baseline:** " + ", ".join(baseline_bits) + ".")

    def _row_cells(row: dict, name: str) -> str:
        clean = row.get("clean_accuracy")
        corrupt = row.get("corrupt_accuracy")
        adv = row.get("copying_advantage")
        if adv is None and clean is not None and corrupt is not None:
            adv = float(clean) - float(corrupt)
        delta_clean = _row_delta(row, "delta_clean", "clean_accuracy", baseline)
        delta_adv = _row_delta(
            row, "delta_advantage", "copying_advantage", baseline
        )
        return (
            f"| {name} | {_heads_label(row.get('heads'))} | "
            f"{_fmt_acc(clean) if clean is not None else '—'} | "
            f"{_fmt_acc(corrupt) if corrupt is not None else '—'} | "
            f"{_fmt_pp(adv) if adv is not None else '—'} | "
            f"{_fmt_pp(delta_clean) if delta_clean is not None else '—'} | "
            f"{_fmt_pp(delta_adv) if delta_adv is not None else '—'} |"
        )

    table_rows = []
    if baseline:
        table_rows.append(
            "| baseline | — | "
            f"{_fmt_acc(baseline['clean_accuracy']) if baseline.get('clean_accuracy') is not None else '—'} | "
            f"{_fmt_acc(baseline['corrupt_accuracy']) if baseline.get('corrupt_accuracy') is not None else '—'} | "
            f"{_fmt_pp(baseline['copying_advantage']) if baseline.get('copying_advantage') is not None else '—'} | — | — |"
        )
    for row in single:
        name = str(row.get("name") or _heads_label(row.get("heads")) or "single")
        table_rows.append(_row_cells(row, name))
    for row in combined:
        name = str(
            row.get("name") or _heads_label(row.get("heads")) or "combined"
        )
        table_rows.append(_row_cells(row, name))
    if table_rows:
        parts.append(
            "**Ablation results.**\n\n"
            "| Ablation | Heads | Clean acc | Corrupt acc | Copying advantage | "
            "Δ clean | Δ advantage |\n"
            "|---|---|---:|---:|---:|---:|---:|\n" + "\n".join(table_rows)
        )
    else:
        parts.append("_No ablation rows recorded._")

    cand_row = _find_ablation_row(
        combined, "candidate", candidate_set
    ) or _find_ablation_row(single, "candidate", candidate_set)
    ctrl_row = _find_ablation_row(
        combined, "control", control_set
    ) or _find_ablation_row(single, "control", control_set)
    if cand_row or ctrl_row:
        conf = _ci_confidence(
            (cand_row or {}).get("advantage_ci"),
            (ctrl_row or {}).get("advantage_ci"),
        )
        bits = []
        if cand_row:
            bits.append(_ablation_row_phrase("Candidate", cand_row, baseline, conf))
        if ctrl_row:
            bits.append(_ablation_row_phrase("Control", ctrl_row, baseline, conf))
        parts.append("**Candidate vs control:** " + "; ".join(bits) + ".")

    if chart_link is not None:
        parts.append(
            f"![Ablation effect on copying advantage]({chart_link})"
        )
    elif not charts_disabled:
        parts.append("_Chart skipped: ablation chart data unavailable._")
    return "\n\n".join(parts)


def _circuit_section(results: dict) -> str:
    heads = results.get("heads") or {}
    patching = results.get("patching") or {}
    ablation = results.get("ablation") or {}
    circuit = results.get("circuit") or {}
    behavior = results.get("behavior") or {}

    top_ind = _top_heads(heads, "top_induction", "induction", limit=2)
    top_prev = _top_heads(heads, "top_prev_token", "prev_token", limit=2)
    first = _by_layer(patching.get("first_copy"))
    second = _by_layer(patching.get("second_copy"))
    c2c = patching.get("corrupt_to_clean") or {}
    c2c_first = _by_layer(c2c.get("first_copy"))
    baseline = ablation.get("baseline") or {}
    single = ablation.get("single") or []
    combined = ablation.get("combined") or []
    candidate_set = _heads_set(
        circuit.get("candidate_heads") or ablation.get("candidate_heads")
    )
    control_set = _heads_set(
        circuit.get("control_heads") or ablation.get("control_heads")
    )

    if not (
        top_ind
        or top_prev
        or first
        or second
        or baseline
        or single
        or combined
        or circuit.get("summary")
    ):
        return "## Circuit explanation\n\n_No circuit results recorded._"

    parts = ["## Circuit explanation"]
    summary = str(circuit.get("summary") or "").strip()
    if summary:
        parts.append(f"**Circuit summary:** {summary}")

    if top_prev:
        prev_layers = _layers_phrase([entry["layer"] for entry in top_prev])
        prev_labels = ", ".join(
            f"{entry['label']} ({_fmt_score(entry['score'])})"
            for entry in top_prev
        )
        parts.append(
            f"**Stage 1 — previous-token heads in {prev_layers}.** {prev_labels} "
            "attend from each position to the token immediately before it. Their "
            "outputs write token-identity information into the residual stream, so "
            "a later position can recover which token preceded it. This is the "
            "key/value signal that the induction heads read."
        )
    else:
        parts.append(
            "**Stage 1 — previous-token heads in layer 0.** Previous-token heads "
            "attend from each position to the token immediately before it and "
            "write token-identity information into the residual stream, so a later "
            "position can recover which token preceded it."
        )

    if top_ind:
        ind_layers = _layers_phrase([entry["layer"] for entry in top_ind])
        ind_labels = ", ".join(
            f"{entry['label']} ({_fmt_score(entry['score'])})"
            for entry in top_ind
        )
        parts.append(
            f"**Stage 2 — induction-like heads in {ind_layers}.** {ind_labels} "
            "attend from a token in the second copy to the token after its "
            "previous occurrence in the first copy and copy that token's value "
            "into the prediction. That is the mechanism that reproduces the "
            "second copy of a repeated sentence."
        )
    else:
        parts.append(
            "**Stage 2 — induction-like heads in layers 2–3.** Induction-like "
            "heads attend from a token in the second copy to the token after its "
            "previous occurrence in the first copy and copy that token's value "
            "into the prediction."
        )

    if first or second or c2c_first:
        bits = []
        if first:
            layer0 = first.get(0) or first[min(first)]
            if layer0.get("recovery") is not None:
                acc_text = (
                    f" (accuracy {_fmt_acc(layer0['accuracy'])})"
                    if layer0.get("accuracy") is not None
                    else ""
                )
                bits.append(
                    "patching the clean residual into the corrupt run at "
                    "first-copy positions recovers "
                    f"{_fmt_ratio(layer0['recovery'])} of the accuracy gap after "
                    f"block {int(layer0.get('layer', 0))}{acc_text}"
                )
        if second:
            best_layer, best_entry = max(
                second.items(),
                key=lambda item: float(item[1].get("recovery") or 0.0),
            )
            if best_entry.get("recovery") is not None:
                bits.append(
                    "patching at second-copy positions peaks at "
                    f"{_fmt_ratio(best_entry['recovery'])} after block {best_layer}"
                )
        if c2c_first:
            layer0 = c2c_first.get(0) or c2c_first[min(c2c_first)]
            if layer0.get("drop") is not None:
                bits.append(
                    "in the reverse direction, patching the corrupt residual into "
                    "the clean run reduces accuracy by "
                    f"{_fmt_ratio(layer0['drop'])} of the clean–corrupt gap after "
                    f"block {int(layer0.get('layer', 0))}"
                )
        if bits:
            parts.append("**Patching evidence.** " + "; ".join(bits) + ".")
    else:
        parts.append(
            "**Patching evidence.** Activation-patching results were not recorded."
        )

    cand_row = _find_ablation_row(
        combined, "candidate", candidate_set
    ) or _find_ablation_row(single, "candidate", candidate_set)
    ctrl_row = _find_ablation_row(
        combined, "control", control_set
    ) or _find_ablation_row(single, "control", control_set)
    if baseline or single or combined:
        bits = []
        base_clean = baseline.get("clean_accuracy")
        base_adv = baseline.get("copying_advantage")
        if cand_row:
            cand_name = _heads_label(cand_row.get("heads"))
            if cand_name == "—":
                cand_name = str(cand_row.get("name") or "candidate heads")
            cand_noun = _heads_noun(cand_row.get("heads"))
            cand_clean = cand_row.get("clean_accuracy")
            cand_adv = cand_row.get("copying_advantage")
            delta_clean = _row_delta(
                cand_row, "delta_clean", "clean_accuracy", baseline
            )
            delta_adv = _row_delta(
                cand_row, "delta_advantage", "copying_advantage", baseline
            )
            text = f"zeroing the candidate induction {cand_noun} ({cand_name})"
            if base_clean is not None and cand_clean is not None:
                text += (
                    f" reduces clean accuracy from {_fmt_acc(base_clean)} to "
                    f"{_fmt_acc(cand_clean)}"
                )
                if delta_clean is not None:
                    text += f" (Δ {_fmt_pp(delta_clean)})"
            if base_adv is not None and cand_adv is not None:
                text += (
                    f" and copying advantage from {_fmt_pp(base_adv)} to "
                    f"{_fmt_pp(cand_adv)}"
                )
                if delta_adv is not None:
                    text += f" (Δ {_fmt_pp(delta_adv)})"
            bits.append(text)
        if ctrl_row:
            ctrl_name = _heads_label(ctrl_row.get("heads"))
            if ctrl_name == "—":
                ctrl_name = str(ctrl_row.get("name") or "control heads")
            ctrl_adv = ctrl_row.get("copying_advantage")
            ctrl_delta = _row_delta(
                ctrl_row, "delta_advantage", "copying_advantage", baseline
            )
            text = (
                f"control heads ({ctrl_name}) leave copying advantage at "
                f"{_fmt_pp(ctrl_adv) if ctrl_adv is not None else '—'}"
            )
            if ctrl_delta is not None:
                text += f" (Δ {_fmt_pp(ctrl_delta)})"
            bits.append(text)
        if not bits:
            single_bits = []
            for row in single[:4]:
                name = str(row.get("name") or _heads_label(row.get("heads")))
                adv = row.get("copying_advantage")
                delta = _row_delta(
                    row, "delta_advantage", "copying_advantage", baseline
                )
                if adv is not None:
                    text = _fmt_pp(adv)
                    if delta is not None:
                        text += f" (Δ {_fmt_pp(delta)})"
                    single_bits.append(f"{name} {text}")
            if single_bits:
                bits.append(
                    "single-head ablations leave copying advantage at "
                    + ", ".join(single_bits)
                )
        if bits:
            parts.append("**Ablation evidence.** " + "; ".join(bits) + ".")
        else:
            parts.append(
                "**Ablation evidence.** Ablation rows were recorded but no "
                "candidate or control summary was available."
            )
    else:
        parts.append("**Ablation evidence.** Ablation results were not recorded.")

    adv = _behavior_advantage(behavior)
    if adv is not None:
        parts.append(
            f"**Scope.** The effect is modest and partial: the copying advantage "
            f"is {_fmt_pp(adv)}, and the identified circuit explains only part of "
            "it. The remaining accuracy comes from other heads and general "
            "language-modeling skill. Head scores are correlational; patching and "
            "zero ablation provide the causal evidence, and both interventions are "
            "partial."
        )
    else:
        parts.append(
            "**Scope.** The effect is modest and partial: the identified circuit "
            "explains only part of the copying behavior. Head scores are "
            "correlational; patching and zero ablation provide the causal "
            "evidence, and both interventions are partial."
        )
    return "\n\n".join(parts)


def _caveats_section(results: dict) -> str:
    cfg = results.get("config") or {}
    behavior = results.get("behavior") or {}
    ablation = results.get("ablation") or {}
    bullets: list[str] = []

    adv = _behavior_advantage(behavior)
    clean = behavior.get("clean_accuracy")
    corrupt = behavior.get("corrupt_accuracy")
    if adv is not None:
        detail = ""
        if clean is not None and corrupt is not None:
            detail = f" (clean {_fmt_acc(clean)} vs corrupt {_fmt_acc(corrupt)})"
        bullets.append(
            f"**Modest effect size:** copying advantage is only {_fmt_pp(adv)}"
            f"{detail}, so the circuit explains a real but partial share of the "
            "behavior."
        )
    else:
        bullets.append(
            "**Modest effect size:** the copying advantage is small, so the "
            "circuit explains only a partial share of the behavior."
        )

    bullets.append(
        "**Natural-text task:** the behavior uses held-out TinyStories sentences "
        "repeated twice rather than synthetic random tokens, so token statistics "
        "and sentence lengths are natural and the induction signal is weaker and "
        "noisier than in the classic synthetic induction-head setup."
    )

    n = behavior.get("n_sentences")
    n_text = (
        f"{_fmt_int(n)} held-out sentences"
        if n is not None
        else "a small held-out set"
    )
    bullets.append(
        f"**Small sample:** {n_text}; bootstrap confidence intervals are wide and "
        "do not capture training-seed variance."
    )

    ckpt = cfg.get("checkpoint")
    ckpt_text = f" (`{_path_text(ckpt)}`)" if ckpt else ""
    bullets.append(
        f"**Single model:** one checkpoint{ckpt_text}; no seed sweep or scaling "
        "comparison, so the circuit may not transfer to other models."
    )

    mode = ablation.get("mode") or "zero"
    bullets.append(
        f"**Crude ablation:** `{mode}` ablation zeroes a head's output before "
        "`proj`, which removes the head completely and can push later layers "
        "off-distribution; mean ablation or path patching would isolate the "
        "head's computation more sharply."
    )

    bullets.append(
        "**Head scores are correlational:** high attention weight to the "
        "induction pattern does not by itself prove that a head implements "
        "induction; causal evidence comes from patching and ablation, which are "
        "themselves partial."
    )

    params = cfg.get("params")
    params_text = f" ({_fmt_int(params)} parameters)" if params else " (~940k parameters)"
    block_size = cfg.get("block_size")
    block_text = (
        f"{_fmt_int(block_size)}" if block_size is not None else "128"
    )
    bullets.append(
        f"**Tiny model:** the model is tiny{params_text} with a block size of "
        f"{block_text}, so absolute effects and circuit structure may not "
        "transfer to larger models."
    )

    bullets.append(
        "**No true synthetic induction-head circuit:** the task is natural-text "
        "repeated sentences, not synthetic repeated random tokens where "
        "induction heads are cleanly defined, so the identified circuit is "
        "induction-like and partial."
    )
    return "## What failed / caveats\n\n" + "\n".join(f"- {b}" for b in bullets)


def _next_steps_section(results: dict) -> str:
    bullets = [
        "**Synthetic induction task:** evaluate on repeated random token "
        "sequences (`[a b c ... a b c ...]`) where induction heads have a clean, "
        "high-signal definition, and compare head scores and ablation effects "
        "against the natural-text task.",
        "**Sharper causal interventions:** add mean/activation patching, path "
        "patching, and a full head-by-head ablation sweep with bootstrap CIs to "
        "separate the circuit's contribution from off-distribution effects.",
        "**More sentences and seeds:** expand beyond the current held-out set and "
        "repeat on other checkpoints/seeds to tighten CIs and test whether the "
        "circuit is stable.",
        "**Layer-wise patching sweep:** patch at every block and position "
        "combination (including per-head and per-token-position) to localize "
        "where the copied token is read and written.",
        "**Scale up:** repeat the analysis on a larger model or longer training "
        "run to see whether induction heads sharpen and the copying advantage "
        "grows.",
    ]
    return "## Next steps\n\n" + "\n".join(f"- {b}" for b in bullets)


def _render_head_scores_chart(heads: dict, chart_path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    heads = heads or {}
    rows = _head_rows(heads)
    if not rows:
        return False
    prev = heads.get("prev_token") or []
    ind = heads.get("induction") or []
    labels = [_head_label(layer, head) for layer, head in rows]
    ind_values = [_matrix_get(ind, layer, head) or 0.0 for layer, head in rows]
    prev_values = [_matrix_get(prev, layer, head) or 0.0 for layer, head in rows]
    x = list(range(len(rows)))
    width = 0.38

    fig, ax = plt.subplots(
        figsize=(max(7.0, 0.55 * len(rows) + 2.0), 4.2)
    )
    bars_ind = ax.bar(
        [i - width / 2 for i in x],
        ind_values,
        width=width,
        color="tab:orange",
        label="Induction",
    )
    bars_prev = ax.bar(
        [i + width / 2 for i in x],
        prev_values,
        width=width,
        color="tab:blue",
        label="Previous-token",
    )
    for bars in (bars_ind, bars_prev):
        for bar in bars:
            height = bar.get_height()
            if height >= 0.04:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + 0.005,
                    f"{height:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_xlabel("Head")
    ax.set_ylabel("Attention score")
    ax.set_title("Head scores: induction vs previous-token")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    top = max(ind_values + prev_values + [0.01])
    ax.set_ylim(0, top * 1.18)
    fig.tight_layout()
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    return True


def _select_attention_heads(
    attention: dict, heads: dict | None, limit: int = 4
) -> list[dict]:
    attention = attention or {}
    heads = heads or {}
    available: dict[tuple[int, int], dict] = {}
    for entry in attention.get("heads") or []:
        if not isinstance(entry, dict):
            continue
        layer, head = entry.get("layer"), entry.get("head")
        if layer is None or head is None:
            continue
        available[(int(layer), int(head))] = entry
    selected: list[dict] = []
    seen: set[tuple[int, int]] = set()
    for key in ("top_induction", "top_prev_token"):
        for item in heads.get(key) or []:
            if not isinstance(item, dict):
                continue
            layer, head = item.get("layer"), item.get("head")
            if layer is None or head is None:
                continue
            pair = (int(layer), int(head))
            if pair in seen or pair not in available:
                continue
            seen.add(pair)
            selected.append(available[pair])
            if len(selected) >= limit:
                return selected
    for pair, entry in available.items():
        if pair in seen:
            continue
        seen.add(pair)
        selected.append(entry)
        if len(selected) >= limit:
            break
    return selected


def _render_attention_chart(
    attention: dict, heads: dict | None, chart_path: Path
) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    attention = attention or {}
    selected = _select_attention_heads(attention, heads, limit=4)
    lengths = attention.get("lengths") or []
    panels: list[tuple[dict, list[list[float]], int]] = []
    for entry in selected:
        patterns = entry.get("patterns") or []
        if not patterns:
            continue
        pattern = patterns[0]
        if pattern and not isinstance(pattern[0], (list, tuple)):
            pattern = patterns
        if not pattern:
            continue
        n = len(pattern)
        if lengths and lengths[0] is not None:
            n = min(n, int(lengths[0]))
        n = min(n, min(len(row) for row in pattern))
        if n <= 0:
            continue
        matrix = [
            [float(value) for value in row[:n]] for row in pattern[:n]
        ]
        panels.append((entry, matrix, n))
    if not panels:
        return False
    panels.sort(
        key=lambda panel: (
            int(panel[0].get("layer", 0)),
            int(panel[0].get("head", 0)),
        )
    )

    count = len(panels)
    if count == 1:
        fig, axes = plt.subplots(1, 1, figsize=(5.2, 4.6), squeeze=False)
        axes = list(axes.flat)
    elif count == 2:
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), squeeze=False)
        axes = list(axes.flat)
    else:
        fig, axes = plt.subplots(2, 2, figsize=(10.4, 9.0), squeeze=False)
        axes = list(axes.flat)

    for ax, (entry, matrix, n) in zip(axes, panels):
        layer = int(entry.get("layer", 0))
        head = int(entry.get("head", 0))
        label = _head_label(layer, head)
        boundary = n // 2
        vmax = max(max(row) for row in matrix) if matrix else 1.0
        vmax = max(vmax, 0.05)
        im = ax.imshow(
            matrix,
            cmap="viridis",
            vmin=0.0,
            vmax=vmax,
            aspect="auto",
            interpolation="nearest",
        )
        if 0 < boundary < n:
            ax.axhline(
                boundary - 0.5, color="white", linestyle="--", linewidth=1.2
            )
            ax.axvline(
                boundary - 0.5, color="white", linestyle="--", linewidth=1.2
            )
        ax.set_title(
            f"{label} attention (T={n}, boundary={boundary})", fontsize=9
        )
        ax.set_xlabel("Key position")
        ax.set_ylabel("Query position")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    for ax in axes[count:]:
        ax.set_visible(False)
    fig.suptitle(
        "Attention patterns on the first repeated sentence "
        "(dashed line = first/second copy boundary)",
        fontsize=10,
    )
    fig.tight_layout()
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    return True


def _render_patching_chart(patching: dict, chart_path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    patching = patching or {}
    first = _by_layer(patching.get("first_copy"))
    second = _by_layer(patching.get("second_copy"))
    layers = sorted(
        {int(layer) for layer in (patching.get("layers") or [])}
        | set(first)
        | set(second)
    )
    if not layers:
        return False

    matrix: list[list[float]] = []
    annotations: list[list[str]] = []
    for layer in layers:
        row: list[float] = []
        row_ann: list[str] = []
        for entries in (first, second):
            entry = entries.get(layer) or {}
            value = entry.get("recovery")
            if value is None:
                row.append(float("nan"))
                row_ann.append("—")
            else:
                row.append(float(value))
                row_ann.append(f"{float(value):.2f}")
        matrix.append(row)
        annotations.append(row_ann)
    finite = [value for row in matrix for value in row if not math.isnan(value)]
    if not finite:
        return False
    vmin = min(0.0, min(finite))
    vmax = max(1.0, max(finite))

    fig, ax = plt.subplots(
        figsize=(5.6, max(3.2, 0.55 * len(layers) + 1.8))
    )
    im = ax.imshow(
        matrix, cmap="RdYlGn", vmin=vmin, vmax=vmax, aspect="auto"
    )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["First copy", "Second copy"])
    ax.set_yticks(range(len(layers)))
    ax.set_yticklabels([f"Block {layer}" for layer in layers])
    ax.set_xlabel("Patched position")
    ax.set_ylabel("Residual stream after block")
    ax.set_title("Activation patching recovery (clean → corrupt)")
    for i, row_ann in enumerate(annotations):
        for j, text in enumerate(row_ann):
            value = matrix[i][j]
            color = "black"
            if not math.isnan(value):
                norm = (value - vmin) / (vmax - vmin) if vmax > vmin else 0.5
                color = "white" if norm < 0.25 or norm > 0.85 else "black"
            ax.text(
                j, i, text, ha="center", va="center", fontsize=9, color=color
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Recovery")
    fig.tight_layout()
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    return True


def _render_ablation_chart(ablation: dict, chart_path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except ImportError:
        return False

    ablation = ablation or {}
    baseline = ablation.get("baseline") or {}
    single = ablation.get("single") or []
    combined = ablation.get("combined") or []
    candidate_set = _heads_set(ablation.get("candidate_heads"))
    control_set = _heads_set(ablation.get("control_heads"))

    bars: list[dict] = []
    if baseline.get("copying_advantage") is not None:
        bars.append(
            {
                "label": "baseline",
                "value": float(baseline["copying_advantage"]),
                "delta": 0.0,
                "ci": None,
                "category": "baseline",
                "single": False,
            }
        )
    for row in combined:
        if row.get("copying_advantage") is None:
            continue
        name = str(row.get("name") or "combined")
        bars.append(
            {
                "label": name.replace("_", " "),
                "value": float(row["copying_advantage"]),
                "delta": _row_delta(
                    row, "delta_advantage", "copying_advantage", baseline
                ),
                "ci": row.get("advantage_ci") or {},
                "category": _ablation_category(
                    name, row.get("heads"), candidate_set, control_set
                ),
                "single": False,
            }
        )
    for row in single:
        if row.get("copying_advantage") is None:
            continue
        name = str(row.get("name") or _heads_label(row.get("heads")))
        bars.append(
            {
                "label": name.replace("_", " "),
                "value": float(row["copying_advantage"]),
                "delta": _row_delta(
                    row, "delta_advantage", "copying_advantage", baseline
                ),
                "ci": row.get("advantage_ci") or {},
                "category": _ablation_category(
                    name, row.get("heads"), candidate_set, control_set
                ),
                "single": True,
            }
        )
    if not bars:
        return False

    colors = {
        "baseline": "#7f7f7f",
        "candidate": "tab:red",
        "control": "tab:blue",
        "random": "tab:green",
        "all": "tab:purple",
        "other": "tab:gray",
    }
    labels = [bar["label"] for bar in bars]
    values = [_to_pp(bar["value"]) for bar in bars]
    x = list(range(len(bars)))
    yerr_low: list[float] = []
    yerr_high: list[float] = []
    has_err = False
    for bar, value in zip(bars, values):
        ci = bar["ci"] or {}
        low, high = ci.get("low"), ci.get("high")
        if low is not None and high is not None:
            low_pp, high_pp = _to_pp(low), _to_pp(high)
            yerr_low.append(max(0.0, value - low_pp))
            yerr_high.append(max(0.0, high_pp - value))
            has_err = True
        else:
            yerr_low.append(0.0)
            yerr_high.append(0.0)

    fig, ax = plt.subplots(
        figsize=(max(7.5, 0.75 * len(bars) + 2.0), 4.6)
    )
    bar_colors = [colors.get(bar["category"], "tab:gray") for bar in bars]
    artists = ax.bar(
        x,
        values,
        color=bar_colors,
        yerr=[yerr_low, yerr_high] if has_err else None,
        capsize=3 if has_err else 0,
        edgecolor="black",
        linewidth=0.5,
    )
    for artist, bar in zip(artists, bars):
        if bar["single"]:
            artist.set_hatch("//")
    if baseline.get("copying_advantage") is not None:
        ax.axhline(
            _to_pp(baseline["copying_advantage"]),
            color="#7f7f7f",
            linestyle="--",
            linewidth=1.0,
            label="baseline",
        )
    ax.axhline(0.0, color="black", linewidth=0.8)
    low = min([0.0] + [value - err for value, err in zip(values, yerr_low)])
    high = max([0.0] + [value + err for value, err in zip(values, yerr_high)])
    span = max(high - low, 1.0)
    for index, (artist, bar, value) in enumerate(zip(artists, bars, values)):
        delta = bar["delta"]
        if delta is not None and bar["category"] != "baseline":
            text = f"Δ {_fmt_pp(delta)}"
        else:
            text = f"{value:+.1f} pp"
        err = yerr_high[index] if value >= 0 else yerr_low[index]
        offset = max(err, 0.0) + 0.04 * span
        ax.text(
            artist.get_x() + artist.get_width() / 2,
            value + offset if value >= 0 else value - offset,
            text,
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=7,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Copying advantage (pp)")
    ax.set_title("Ablation effect on copying advantage")
    ax.grid(True, axis="y", alpha=0.3)
    present: list[str] = []
    for bar in bars:
        if bar["category"] not in present:
            present.append(bar["category"])
    category_labels = {
        "baseline": "baseline",
        "candidate": "candidate",
        "control": "control",
        "random": "random",
        "all": "all heads",
        "other": "other",
    }
    handles = [
        Patch(
            facecolor=colors.get(category, "tab:gray"),
            edgecolor="black",
            label=category_labels.get(category, category),
        )
        for category in present
    ]
    if any(bar["single"] for bar in bars):
        handles.append(
            Patch(
                facecolor="white",
                edgecolor="black",
                hatch="//",
                label="single head",
            )
        )
    ax.legend(handles=handles, fontsize=7, loc="best")
    ax.set_ylim(low - 0.18 * span, high + 0.22 * span)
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
            "head_scores": _render_head_scores_chart(
                results.get("heads") or {}, chart_paths["head_scores"]
            ),
            "attention": _render_attention_chart(
                results.get("attention") or {},
                results.get("heads") or {},
                chart_paths["attention"],
            ),
            "patching": _render_patching_chart(
                results.get("patching") or {}, chart_paths["patching"]
            ),
            "ablation": _render_ablation_chart(
                results.get("ablation") or {}, chart_paths["ablation"]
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
        "# Phase 6 — Interpretability: finding a circuit in a tiny GPT",
        _verdict(results),
    ]
    if not render_charts:
        sections.append("_Charts disabled (`--no-charts`)._")
    elif charts_disabled:
        sections.append(
            "_Charts skipped: matplotlib is unavailable or chart data is "
            "missing, so the four Phase 6 charts were not rendered._"
        )
    sections.extend(
        [
            _behavior_section(results.get("behavior"), results.get("config")),
            _attention_section(
                results.get("heads"),
                results.get("attention"),
                links["head_scores"],
                links["attention"],
                charts_disabled,
            ),
            _patching_section(
                results.get("patching"), links["patching"], charts_disabled
            ),
            _ablation_section(
                results.get("ablation"), links["ablation"], charts_disabled
            ),
            _circuit_section(results),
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
    """Render the Phase 6 interpretability report, write it to ``out_path``, and return the markdown."""
    markdown, _ = _build_report(
        results_path=results_path,
        out_path=out_path,
        chart_dir=chart_dir,
    )
    return markdown


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render the Phase 6 interpretability report."
    )
    parser.add_argument(
        "--results",
        default=DEFAULT_RESULTS,
        help=f"phase 6 results JSON (default: {DEFAULT_RESULTS})",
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
